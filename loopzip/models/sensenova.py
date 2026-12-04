"""Physical token compaction for the released SenseNova Loop implementation.

The physical weights, mHC routing and linear-attention updates stay native.
Every execution has an independent cache. Causal visibility uses sequence order;
M-RoPE keeps original coordinates after compaction. All text tokens survive.
"""

import importlib
import types

import torch
from transformers.cache_utils import DynamicCache
from transformers.models.qwen3_5 import modeling_qwen3_5 as hf

from ..aggregation import VisualContext, aggregate
from ..config import schedule


def psi(value, gate, weight):
    x = value.transpose(0, 1) * gate.float()
    return x.reshape(x.shape[0], -1) @ weight.float().T


def fit_gqa(views, rows, local_visual, gates, weight, groups, ridge):
    """Ridge fit in native KV coordinates; shared Q heads have one correction.

    Summation over grouped query-head adjoints enforces the actual GQA value
    sharing instead of installing independent corrections that cannot exist.
    """
    matrices, errors = [], []
    for view in views:
        a = view["logits"][:, :, rows].softmax(-1)
        matrices.append(a[:, :, local_visual])
        errors.append(view["output"] - a @ view["values"][:, rows])
    p = matrices[0].shape[1]
    heads, k = matrices[0].shape[0], matrices[0].shape[2]
    kvheads, dim = heads // groups, errors[0].shape[-1]

    def expand(x):
        return x.repeat_interleave(groups, dim=0)

    def adjoint(y, a, gate):
        z = (y @ weight.float()).reshape(p, heads, dim) * gate.float()
        z = a.mT @ z.transpose(0, 1)
        return z.reshape(kvheads, groups, k, dim).sum(1)

    def normal(x):
        return (
            sum(
                adjoint(psi(a @ expand(x), g, weight), a, g)
                for a, g in zip(matrices, gates)
            )
            / (2 * p)
            + ridge * x
        )

    rhs = sum(
        adjoint(psi(e, g, weight), a, g) for a, e, g in zip(matrices, errors, gates)
    ) / (2 * p)
    x = torch.zeros_like(rhs)
    residual = rhs.clone()
    direction = residual.clone()
    squared = residual.square().sum()
    initial = squared.sqrt()
    steps = 0
    for i in range(32):
        if initial == 0:
            break
        product = normal(direction)
        curvature = (direction * product).sum()
        if not torch.isfinite(curvature) or curvature <= 0:
            raise RuntimeError("Invalid shared GQA fit curvature")
        alpha = squared / curvature
        x += alpha * direction
        residual -= alpha * product
        updated = residual.square().sum()
        steps = i + 1
        if updated.sqrt() <= 1e-5 * initial:
            break
        direction = residual + updated / squared * direction
        squared = updated
    target = psi(errors[1], gates[1], weight)
    effect = psi(matrices[1] @ expand(x), gates[1], weight)
    denom = effect.square().sum()
    gamma = ((effect * target).sum() / denom).clamp(0, 1) if denom > 0 else denom * 0
    return gamma * x, dict(cg_iterations=steps, gamma=float(gamma))


class SenseNovaAdapter:
    def __init__(self, model, config):
        self.config = config
        self.model = model
        self.text = model.model.language_model
        self.native_module = importlib.import_module(type(self.text).__module__)
        self.original_forward = self.text.forward
        self.text.forward = types.MethodType(self.text_forward, self.text)
        self.original_attn = {}
        for i, layer in enumerate(self.text.layers):
            if hasattr(layer, "self_attn"):
                attn = layer.self_attn
                self.original_attn[i] = attn.forward
                attn.forward = types.MethodType(self.attention_forward, attn)
        self.encoder_handle = model.model.visual.blocks[
            -1
        ].attn.register_forward_pre_hook(self.encoder_probe, with_kwargs=True)

    def close(self):
        self.encoder_handle.remove()
        self.text.forward = self.original_forward
        for index, forward in self.original_attn.items():
            self.text.layers[index].self_attn.forward = forward

    def reset(self, input_ids, instruction_positions=None):
        self.prefill = True
        self.execution = -1
        self.original_visual = (
            (input_ids[0] == self.model.config.image_token_id).nonzero().flatten()
        )
        self.visual = self.original_visual.clone()
        self.n = len(self.visual)
        if self.n == 0:
            raise ValueError("LoopZip expects one image prompt")
        self.original_length = input_ids.shape[1]
        self.instruction = instruction_positions
        if self.instruction is None:
            start = int(self.visual[-1]) + 1
            if (
                start < input_ids.shape[1]
                and int(input_ids[0, start]) == self.model.config.vision_end_token_id
            ):
                start += 1
            end = (
                (input_ids[0, start:] == self.model.config.eos_token_id)
                .nonzero()
                .flatten()
            )
            end = start + int(end[0]) if len(end) else input_ids.shape[1]
            self.instruction = torch.arange(start, end, device=input_ids.device)
        self.token_ids = torch.arange(input_ids.shape[1], device=input_ids.device)
        self.received = self.history = self.pending_keep = None
        self.counts = []
        self.fit_stats = self._vision_features = None
        self.k, self.k0, self.k1 = schedule(self.n, self.config.retention, 56, 32)

    @torch.no_grad()
    def encoder_probe(self, module, args, kwargs):
        if self.k0 == self.n:
            return
        hidden = args[0] if args else kwargs["hidden_states"]
        seq = len(hidden)
        q, k, _ = (
            module.qkv(hidden)
            .reshape(seq, 3, module.num_heads, -1)
            .permute(1, 0, 2, 3)
            .unbind(0)
        )
        q, k = hf.apply_rotary_pos_emb_vision(q, k, *kwargs["position_embeddings"])
        q, k = q.transpose(0, 1).float(), k.transpose(0, 1).float()
        scores = torch.zeros(seq, device=q.device)
        boundaries = kwargs["cu_seqlens"].tolist()
        for start, end in zip(boundaries, boundaries[1:]):
            for s in range(start, end, 128):
                a = (
                    q[:, s : min(s + 128, end)] @ k[:, start:end].mT * module.scaling
                ).softmax(-1)
                scores[start:end] += a.sum((0, 1)) / (module.num_heads * (end - start))
        self.received = scores.reshape(-1, 4).mean(-1)

    def gather(self, hidden, positions, keep, embeddings=None):
        keep = keep.sort().values
        selected = self.visual[keep]
        mask = torch.ones(hidden.shape[1], dtype=torch.bool, device=hidden.device)
        mask[self.visual] = False
        mask[selected] = True
        rows = mask.nonzero().flatten()
        hidden = hidden.index_select(1, rows)
        positions = positions.index_select(-1, rows)
        self.token_ids = self.token_ids[rows]
        self.visual = torch.searchsorted(rows, selected)
        if embeddings is not None:
            hidden[:, self.visual] = embeddings.unsqueeze(0)
        return hidden, positions, rows

    def frontend(self, hidden, positions):
        if self.k0 == self.n:
            return hidden, positions
        packed = self._vision_features.reshape(self.n, -1)
        merger = self.model.model.visual.merger

        def project(features):
            return merger(features.reshape(-1, self._vision_features.shape[-1]))

        emb = hidden[0, self.visual]
        rows = torch.isin(self.token_ids, self.instruction).nonzero().flatten()
        ctx = VisualContext(
            packed, emb, 1, self.n, hidden[0, rows], project, self.received
        )
        pool = aggregate(ctx, self.k0, self.config.dominant_fraction)
        hidden, positions, _ = self.gather(hidden, positions, pool.vidx, pool.emb)
        return hidden, positions

    def text_forward(
        self,
        text,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        hidden = (
            text.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        )
        if (
            past_key_values is None
            or getattr(past_key_values, "_loop_execution_plan", None) != text._loop_plan
        ):
            past_key_values = DynamicCache(config=text._loop_cache_config)
            past_key_values._loop_execution_plan = text._loop_plan
        if position_ids is None:
            offset = 0 if self.prefill else self.original_length + self.decode_index
            position_ids = (
                torch.arange(hidden.shape[1], device=hidden.device)
                .view(1, 1, -1)
                .expand(3, 1, -1)
                + offset
            )
        elif position_ids.shape[0] == 4:
            position_ids = position_ids[1:]
        if self.prefill:
            hidden, position_ids = self.frontend(hidden, position_ids)
        for execution, physical in enumerate(text._loop_plan):
            self.execution = execution
            if self.prefill and self.pending_keep is not None:
                hidden, position_ids, _ = self.gather(
                    hidden, position_ids, self.pending_keep
                )
                self.pending_keep = None
            if self.prefill:
                self.counts.append(len(self.visual))
            pe = text.rotary_emb(hidden, position_ids)
            cache = self.native_module._VisitCache(past_key_values, physical, execution)
            hidden = text.layers[physical](
                hidden,
                position_embeddings=pe,
                attention_mask=None,
                position_ids=None,
                past_key_values=cache,
                use_cache=True,
            )
        return hf.Qwen3_5ModelOutputWithPast(
            last_hidden_state=text.norm(hidden), past_key_values=past_key_values
        )

    def queries(self, sample=False):
        rows = torch.isin(self.token_ids, self.instruction).nonzero().flatten()
        if not len(rows):
            rows = self.token_ids.new_tensor([len(self.token_ids) - 1])
        limit = self.config.max_queries
        if sample and len(rows) > limit:
            rows = rows[
                torch.linspace(0, len(rows) - 1, limit, device=rows.device)
                .round()
                .long()
            ]
        return rows

    def view(self, q, k, v, queries, scaling):
        logits = q[0, :, queries].float() @ k[0].float().mT * scaling
        visible = torch.arange(k.shape[-2], device=q.device)[None] <= queries[:, None]
        logits.masked_fill_(~visible[None], -torch.inf)
        attention = logits.softmax(-1)
        return dict(
            logits=logits,
            attention=attention,
            values=v[0].float(),
            output=attention @ v[0].float(),
        )

    def attention_forward(
        self,
        attn,
        hidden_states,
        position_embeddings,
        attention_mask=None,
        past_key_values=None,
        **kwargs,
    ):
        shape = hidden_states.shape[:-1]
        hs = (*shape, -1, attn.head_dim)
        qraw, gate = (
            attn.q_proj(hidden_states).view(*shape, -1, 2 * attn.head_dim).chunk(2, -1)
        )
        gate = gate.reshape(*shape, -1)
        q = attn.q_norm(qraw.reshape(hs)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden_states).view(hs)).transpose(1, 2)
        v = attn.v_proj(hidden_states).view(hs).transpose(1, 2)
        q, k = hf.apply_rotary_pos_emb(q, k, *position_embeddings)
        if self.prefill and self.execution in (7, 31) and self.k1 < self.k0:
            expandedk = hf.repeat_kv(k, attn.num_key_value_groups)
            expandedv = hf.repeat_kv(v, attn.num_key_value_groups)
            queries = self.queries(True)
            view = self.view(q, expandedk, expandedv, queries, attn.scaling)
            g = (
                gate[0, queries]
                .reshape(len(queries), q.shape[1], q.shape[-1])
                .sigmoid()
                .float()
            )
            if self.execution == 7:
                self.history = (view, g)
            else:
                views = [self.history[0], view]
                gates = [self.history[1], g]
                scores = torch.stack(
                    [x["attention"][:, :, self.visual].mean((0, 1)) for x in views]
                ).mean(0)
                keep = (
                    scores.argsort(descending=True, stable=True)[: self.k1]
                    .sort()
                    .values
                )
                mask = torch.ones(shape[1], device=q.device, dtype=torch.bool)
                mask[self.visual] = False
                mask[self.visual[keep]] = True
                local_rows = mask.nonzero().flatten()
                locvis = torch.searchsorted(local_rows, self.visual[keep])
                correction, stats = fit_gqa(
                    views,
                    local_rows,
                    locvis,
                    gates,
                    attn.o_proj.weight,
                    attn.num_key_value_groups,
                    self.config.ridge,
                )
                k = k[:, :, local_rows]
                v = v[:, :, local_rows].clone()
                original = v[0, :, locvis].float()
                updated = (original + correction).to(v.dtype)
                if not torch.isfinite(updated).all():
                    raise RuntimeError("Nonfinite fitted values")
                v[0, :, locvis] = updated
                stats.update(
                    kv_groups=attn.num_key_value_groups,
                    observation_executions=[7, 31],
                    fitted_slot=31,
                    k0=self.k0,
                    k1=self.k1,
                )
                self.fit_stats = stats
                self.pending_keep = keep
                self.history = None
                attention_mask = torch.zeros(
                    shape[1], len(local_rows), device=q.device, dtype=q.dtype
                )
                attention_mask.masked_fill_(
                    local_rows[None] > torch.arange(shape[1], device=q.device)[:, None],
                    -torch.inf,
                )
                attention_mask = attention_mask[None, None]
        if past_key_values is not None:
            k, v = past_key_values.update(k, v, attn.layer_idx)
        interface = hf.ALL_ATTENTION_FUNCTIONS.get_interface(
            "sdpa", hf.eager_attention_forward
        )
        out, _ = interface(
            attn, q, k, v, attention_mask, dropout=0.0, scaling=attn.scaling
        )
        out = out.reshape(*shape, -1).contiguous() * gate.sigmoid()
        return attn.o_proj(out), None

    def stats(self):
        return dict(
            original_visual_tokens=self.n,
            native_query_visual_counts=self.counts,
            avg_retention=sum(self.counts) / (56 * self.n),
            loopzip=self.fit_stats,
        )

    @torch.inference_mode()
    def generate(self, inputs, max_new_tokens, select_token, *, ignore_eos=False):
        self.reset(inputs["input_ids"])

        # Capture native encoder outputs before the nonlinear merger for candidate aggregation.
        def capture(module, args, kwargs, output):
            self._vision_features = output.last_hidden_state

        handle = self.model.model.visual.register_forward_hook(
            capture, with_kwargs=True
        )
        self.model.model.rope_deltas = None
        try:
            out = self.model(**inputs, use_cache=True, logits_to_keep=1)
        finally:
            handle.remove()
        cache = out.past_key_values
        logits = out.logits[:, -1]
        tokens = []
        eos = self.model.generation_config.eos_token_id
        eos = {eos} if isinstance(eos, int) else set(eos or ())
        delta = self.model.model.rope_deltas
        stats = self.stats()
        self.prefill = False
        for i in range(max_new_tokens):
            token = select_token(logits)
            tokens.append(int(token))
            if (not ignore_eos and int(token) in eos) or i + 1 == max_new_tokens:
                break
            self.decode_index = i
            pos = torch.full(
                (3, 1, 1),
                self.original_length + i,
                device=token.device,
                dtype=torch.long,
            )
            if delta is not None:
                pos = pos + delta.reshape(1, 1, 1)
            hidden = self.text(
                input_ids=token.reshape(1, 1),
                position_ids=pos,
                past_key_values=cache,
                use_cache=True,
            )
            cache = hidden.past_key_values
            logits = self.model.lm_head(hidden.last_hidden_state[:, -1])
        self._vision_features = None
        return tokens, stats
