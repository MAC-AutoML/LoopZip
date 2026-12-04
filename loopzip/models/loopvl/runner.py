"""Cached recurrent LoopVL execution with physical visual-state compaction."""

from __future__ import annotations

import time

import torch
from transformers.masking_utils import create_causal_mask

from .hrm_penguin.recurrent.visual_gate import masked_mean
from .hrm_penguin.vision.encoder import _apply_penguin_rotary

from ...config import LoopZipConfig
from ...aggregation import VisualContext
from ...algorithm import LoopZip
from .state import SeqState


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class LoopRunner:
    def __init__(self, model, cfg: LoopZipConfig, algorithm=None):
        self.model = model
        self.rec = model.recurrent_model
        self.cfg = cfg
        self.method = algorithm if algorithm is not None else LoopZip(cfg)
        config = self.rec.config
        self.H = int(config.H_cycles)
        self.L = int(config.L_cycles)
        self.nls = int(config.num_layers_per_stack)
        self.invocations_per_cycle = self.L + 1
        self.embedding_scale = self.rec.embedding_scale
        self.hybrid = self.rec.rope_mode == "hybrid_2d"
        self.zl_init = self.rec.z_L_init
        self.stats: dict = {}

    # ------------------------------------------------------------------ helpers
    def layer_call(self, u: int, l: int) -> int:
        """0-based index of the executed layer call (0..127 for H2L3)."""
        return u * self.nls + l

    def cache_slot(self, u: int, l: int) -> int:
        return u * self.nls + l

    def stack_for(self, u: int):
        return (
            self.rec.L_module
            if (u % self.invocations_per_cycle) < self.L
            else self.rec.H_module
        )

    def pe_for(self, st: SeqState):
        if self.hybrid:
            return self.rec.hybrid_rotary_emb(st.z_H, st.rope_pos)
        return self.rec.rotary_emb(st.z_H, st.rope_pos[0].round().long())

    def mask_for(self, st: SeqState):
        length = st.length
        device = st.z_H.device
        kwargs = {
            "config": self.rec.config,
            "inputs_embeds": st.z_H,
            "attention_mask": torch.ones((1, length), dtype=torch.long, device=device),
            "past_key_values": None,
            "position_ids": torch.arange(length, device=device).unsqueeze(0),
        }
        if self.rec.config.prefix_lm:
            kwargs["block_sequence_ids"] = torch.where(st.token_type == 1, 0, -1)
        return create_causal_mask(**kwargs)

    def refresh(self, st: SeqState) -> None:
        self.mask = self.mask_for(st)
        self.pe = self.pe_for(st)
        self.pos = torch.arange(st.length, device=st.z_H.device).unsqueeze(0)

    def reinject(self, st: SeqState, c: int) -> SeqState:
        """Native LoopVL visual re-injection at the start of cycle ``c`` (returns a new state)."""
        rec = self.rec
        vpos = st.visual_positions()
        if not rec.use_visual_anchor or vpos.numel() == 0:
            return st
        current = st.z_H.index_select(1, vpos)
        instruction_state = masked_mean(st.z_H, st.ins.unsqueeze(0))
        if rec.use_visual_gate:
            gates = rec.visual_gate(current, instruction_state)
        else:
            gates = torch.ones(
                current.shape[:2], dtype=current.dtype, device=current.device
            )
        reinjection = rec.visual_anchor(
            st.anchor.index_select(0, vpos).unsqueeze(0), gates, c
        )
        new = st.copy()
        z_H = st.z_H.clone()
        z_H[:, vpos] = z_H[:, vpos] + reinjection
        new.z_H = z_H
        return new

    # ------------------------------------------------------------------ vision
    def encode(self, batch, need_attention: bool):
        model = self.model
        encoder = model.vision_encoder
        parameter = next(encoder.parameters())
        pixel_values = batch["pixel_values"].to(
            device=parameter.device, dtype=parameter.dtype
        )
        grid_sizes = batch["grid_sizes"].to(parameter.device)
        merge_sizes = batch["merge_sizes"].to(parameter.device)
        captured = {}
        handle = None
        if need_attention:
            attention = encoder.model.encoder.layers[-1].self_attn

            def hook(module, args, kwargs):
                captured["hidden"] = kwargs.get(
                    "hidden_states", args[0] if args else None
                )
                captured["pe"] = kwargs.get(
                    "position_embeddings", args[1] if len(args) > 1 else None
                )

            handle = attention.register_forward_pre_hook(hook, with_kwargs=True)
        try:
            with torch.no_grad():
                features = encoder(pixel_values, grid_sizes, merge_sizes)
        finally:
            if handle is not None:
                handle.remove()
        received = None
        if need_attention:
            received = self._encoder_received_attention(
                encoder.model.encoder.layers[-1].self_attn,
                captured,
                int(merge_sizes[0]),
            )
        return features, model.projector(features), received

    @staticmethod
    def _encoder_received_attention(attn, captured, merge: int) -> torch.Tensor:
        hidden = captured["hidden"]
        cos, sin = captured["pe"]
        shape = (*hidden.shape[:-1], -1, attn.head_dim)
        q = attn.q_norm(attn.q_proj(hidden).view(shape)).transpose(1, 2)
        k = attn.k_norm(attn.k_proj(hidden).view(shape)).transpose(1, 2)
        q, k = _apply_penguin_rotary(q, k, cos, sin)
        if k.shape[1] != q.shape[1]:
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        scale = float(getattr(attn, "scaling", attn.head_dim**-0.5))
        total = torch.zeros(q.shape[2], device=q.device, dtype=torch.float32)
        for head in range(q.shape[1]):
            probs = (q[0, head].float() @ k[0, head].float().T * scale).softmax(dim=-1)
            total += probs.mean(dim=0)
        total /= q.shape[1]
        # patches are packed in (block_row, block_col, merge_row, merge_col) order
        return total.view(-1, merge * merge).mean(dim=1)

    # ------------------------------------------------------------------ prefill
    @torch.no_grad()
    def prefill(self, batch, cache):
        if cache is None or cache.get_seq_length() != 0:
            raise ValueError("Prefill requires an empty cache")
        try:
            return self._prefill(batch, cache)
        finally:
            self.method.close()

    def _prefill(self, batch, cache):
        rec, model = self.rec, self.model
        device = batch["input_ids"].device
        self.method.reset()
        self.stats = {}
        self.cache = cache
        timings = {}
        _sync(device)
        t0 = time.perf_counter()
        header = int(batch["header_length"])
        instruction = int(batch["instruction_length"])
        n = int(batch["visual_token_counts"][0])
        gh, gw = int(batch["grid_heights"][0]), int(batch["grid_widths"][0])
        input_ids = batch["input_ids"]
        features, emb, enc_attn = self.encode(
            batch, self.method.needs_encoder_attention
        )
        _sync(device)
        t1 = time.perf_counter()
        embed = model.language_model.get_input_embeddings()
        instr_ids = input_ids[0, header + n : header + n + instruction]
        ctx = VisualContext(
            features=features,
            emb=emb,
            grid_h=gh,
            grid_w=gw,
            text_emb=embed(instr_ids),
            projector=model.projector,
            enc_attn=enc_attn,
        )
        vset = self.method.pre_llm(ctx)
        n1 = int(vset.emb.shape[0])
        _sync(device)
        t2 = time.perf_counter()

        # ---- assemble the (possibly shorter) sequence exactly like greedy_generate
        placeholder = input_ids[0, header : header + 1].expand(n1)
        ids = torch.cat(
            [input_ids[0, :header], placeholder, input_ids[0, header + n :]]
        ).unsqueeze(0)
        length = ids.shape[1]
        text_embeddings = embed(ids)
        vis = torch.zeros(length, dtype=torch.bool, device=device)
        vis[header : header + n1] = True
        ins = torch.zeros_like(vis)
        ins[header + n1 : header + n1 + instruction] = True
        expanded = vis.view(1, -1, 1).expand_as(text_embeddings)
        replacement = torch.zeros_like(text_embeddings).masked_scatter(
            expanded, vset.emb.to(text_embeddings.dtype).reshape(-1)
        )
        inputs_embeds = (
            torch.where(expanded, replacement, text_embeddings) * self.embedding_scale
        )

        rope = (
            torch.arange(length, device=device)
            .view(1, 1, -1)
            .expand(2, 1, -1)
            .clone()
            .float()
        )
        if self.hybrid and n1:
            if vset.pos is not None:  # e.g. coarse-cell centres
                rope[0, 0, header : header + n1] = (
                    vset.pos[:, 0].to(device).float() + header
                )
                rope[1, 0, header : header + n1] = (
                    vset.pos[:, 1].to(device).float() + header
                )
            else:
                vidx = vset.vidx.to(device)
                rope[0, 0, header : header + n1] = (vidx // gw + header).float()
                rope[1, 0, header : header + n1] = (vidx % gw + header).float()
            text_start = header + max(gh, gw)
            tail = torch.arange(length - header - n1, device=device) + text_start
            rope[:, 0, header + n1 :] = tail.unsqueeze(0)
        token_type = torch.zeros((1, length), dtype=torch.long, device=device)
        token_type[:, : header + n1 + instruction] = 1
        anchor = torch.zeros_like(inputs_embeds[0])
        anchor[vis] = inputs_embeds[0, vis]
        vidx_full = torch.full((length,), -1, dtype=torch.long, device=device)
        vidx_full[vis] = vset.vidx.to(device)
        z_L = (
            rec.z_L_init.to(dtype=inputs_embeds.dtype, device=device)
            .expand_as(inputs_embeds)
            .contiguous()
        )
        st = SeqState(
            z_H=inputs_embeds,
            z_L=z_L,
            token_type=token_type,
            rope_pos=rope,
            vis=vis,
            ins=ins,
            anchor=anchor,
            vidx=vidx_full,
        )
        self.header_length, self.grid_w, self.grid_h = header, gw, gh
        self.refresh(st)
        counts: list[int] = []
        u = 0
        for c in range(self.H):
            new = self.method.on_cycle_start(self, st, c)
            if new is not None:
                st = new
                self.refresh(st)
            st = self.reinject(st, c)
            for inv in range(self.L + 1):
                stack = self.rec.L_module if inv < self.L else self.rec.H_module
                offset = (c * (self.L + 1) + inv) * self.nls
                st.h_run = (st.z_L + st.z_H) if inv < self.L else (st.z_H + st.z_L)
                for l, layer in enumerate(stack.layers):
                    new = self.method.on_layer(self, st, u, l)
                    if new is not None:
                        st = new
                        self.refresh(st)
                    counts.append(st.num_visual)
                    st.h_run = layer(
                        st.h_run,
                        attention_mask=self.mask,
                        past_key_values=cache,
                        position_embeddings=self.pe,
                        position_ids=self.pos,
                        cycle_offset=offset,
                    )
                out = stack.final_norm(st.h_run)
                st.h_run = None
                if inv < self.L:
                    st.z_L = out
                else:
                    st.z_H = out
                u += 1
        logits = model.language_model.lm_head(st.z_H[:, -1])
        _sync(device)
        t3 = time.perf_counter()
        timings.update(
            vision_s=t1 - t0, pre_llm_s=t2 - t1, backbone_s=t3 - t2, prefill_s=t3 - t0
        )
        self.stats.update(
            n=n,
            n_text=length - n1,
            k1=st.num_visual,
            counts=counts,
            avg_retention=(sum(counts) / (len(counts) * n)) if n else 1.0,
            timings=timings,
        )
        self.text_start = header + max(gh, gw)
        self.instruction_length = instruction
        self.final_state = st
        return logits

    # ------------------------------------------------------------------ decode
    @torch.no_grad()
    def decode_step(self, token: torch.Tensor, rope_index: int, cache) -> torch.Tensor:
        rec, model = self.rec, self.model
        device = token.device
        x = (
            model.language_model.get_input_embeddings()(token.view(1, 1))
            * self.embedding_scale
        )
        rope = torch.full((2, 1, 1), rope_index, dtype=torch.long, device=device)
        pe = (
            rec.hybrid_rotary_emb(x, rope)
            if self.hybrid
            else rec.rotary_emb(x, rope[0])
        )
        pos = torch.full((1, 1), rope_index, dtype=torch.long, device=device)
        z_H = x
        z_L = rec.z_L_init.to(dtype=x.dtype, device=device).expand_as(x).contiguous()
        for c in range(self.H):
            for inv in range(self.L + 1):
                stack = rec.L_module if inv < self.L else rec.H_module
                offset = (c * (self.L + 1) + inv) * self.nls
                h = (z_L + z_H) if inv < self.L else (z_H + z_L)
                for layer in stack.layers:
                    h = layer(
                        h,
                        attention_mask=None,
                        past_key_values=cache,
                        position_embeddings=pe,
                        position_ids=pos,
                        cycle_offset=offset,
                    )
                out = stack.final_norm(h)
                if inv < self.L:
                    z_L = out
                else:
                    z_H = out
        return model.language_model.lm_head(z_H[:, -1])


def cache_bytes(cache) -> int:
    total = 0
    for layer in getattr(cache, "layers", []) or []:
        for name in ("keys", "values"):
            tensor = getattr(layer, name, None)
            if isinstance(tensor, torch.Tensor):
                total += tensor.numel() * tensor.element_size()
    return total
