"""Native fused decode with paged attention and shared, unquantized weights."""

import os
import torch
import torch.nn.functional as F


@torch.no_grad()
def pack(model):
    rec = model.recurrent_model
    for stack in (rec.L_module, rec.H_module):
        for layer in stack.layers:
            if hasattr(layer, "_native_qkvg"):
                continue
            a, m = layer.self_attn, layer.mlp
            for name, modules in [
                ("_native_qkvg", (a.q_proj, a.k_proj, a.v_proj, a.gate_proj)),
                ("_native_gate_up", (m.gate_proj, m.up_proj)),
            ]:
                assert all(p.bias is None for p in modules)
                merged = torch.cat([p.weight for p in modules], dim=0)
                start = 0
                for p in modules:
                    rows = p.weight.shape[0]
                    p.weight.data = merged[start : start + rows]
                    start += rows
                layer.register_buffer(name, merged, persistent=False)


class Engine:
    def __init__(self, runner, cache):
        self.model, self.rec = runner.model, runner.rec
        self.H, self.L, self.nls = runner.H, runner.L, runner.nls
        self.scale = runner.embedding_scale
        self.cache = cache
        self.framework = cache.framework
        self.token = torch.zeros(1, device="cuda", dtype=torch.long)
        self.position = torch.zeros((1, 1), device="cuda", dtype=torch.long)
        self.graph = None
        a = self.rec.L_module.layers[0].self_attn
        self.dim, self.hidden = a.head_dim, a.q_proj.weight.shape[1]
        self.eps = self.rec.L_module.layers[0].input_layernorm.eps
        self.ones = torch.ones(self.hidden, device="cuda", dtype=a.q_proj.weight.dtype)
        rope = self.rec.hybrid_rotary_emb
        pos = torch.arange(
            cache.max_decode_position, device="cuda", dtype=torch.float32
        ).unsqueeze(1)
        angles = pos * rope.inv_freq.float().unsqueeze(0)
        self.rope_cache = torch.cat(
            (
                angles.cos() * rope.attention_scaling,
                angles.sin() * rope.attention_scaling,
            ),
            dim=-1,
        ).to(a.q_proj.weight.dtype)
        if self.framework == "vllm":
            from vllm import _custom_ops

            self.ops = _custom_ops
        else:
            import sgl_kernel

            self.ops = sgl_kernel

    def norm(self, x):
        value = x.view(-1, self.hidden)
        if self.framework == "vllm":
            out = torch.empty_like(value)
            self.ops.rms_norm(out, value, self.ones, self.eps)
        else:
            out = self.ops.rmsnorm(value, self.ones, self.eps)
        return out.view_as(x)

    def silu_mul(self, x):
        if self.framework == "vllm":
            out = torch.empty(
                (*x.shape[:-1], x.shape[-1] // 2), device=x.device, dtype=x.dtype
            )
            torch.ops._C.silu_and_mul(out, x)
            return out
        return self.ops.silu_and_mul(x)

    def compute(self):
        rec, model = self.rec, self.model
        x = (
            model.language_model.get_input_embeddings()(self.token.view(1, 1))
            * self.scale
        )
        zH = x
        zL = rec.z_L_init.to(dtype=x.dtype, device=x.device).expand_as(x).contiguous()
        for c in range(self.H):
            for inv in range(self.L + 1):
                stack = rec.L_module if inv < self.L else rec.H_module
                offset = (c * (self.L + 1) + inv) * self.nls
                h = (zL + zH) if inv < self.L else (zH + zL)
                for i, layer in enumerate(stack.layers):
                    a = layer.self_attn
                    q, k, v, gate = F.linear(self.norm(h), layer._native_qkvg).chunk(
                        4, dim=-1
                    )
                    qflat = q.view(-1, self.hidden)
                    kflat = k.view(-1, self.hidden)
                    self.ops.rotary_embedding(
                        self.position.reshape(-1),
                        qflat,
                        kflat,
                        self.dim,
                        self.rope_cache,
                        True,
                    )
                    q = q.view(1, 1, -1, self.dim).transpose(1, 2)
                    k = k.view(1, 1, -1, self.dim).transpose(1, 2)
                    v = v.view(1, 1, -1, self.dim).transpose(1, 2)
                    self.cache.update(k, v, offset + i)
                    out = self.cache.decode_attention(a, q, offset + i)
                    out = (torch.sigmoid(gate.view(1, 1, -1, self.dim)) * out).reshape(
                        1, 1, -1
                    )
                    h = h + F.linear(out, a.o_proj.weight)
                    activated = self.silu_mul(
                        F.linear(self.norm(h), layer._native_gate_up)
                    )
                    h = h + F.linear(activated, layer.mlp.down_proj.weight)
                out = self.norm(h)
                if inv < self.L:
                    zL = out
                else:
                    zH = out
        self.output = model.language_model.lm_head(zH[:, -1])
        self.cache.step.add_(1)
        self.position.add_(1)

    def prepare(self, position):
        self.cache.ready(self.rec.L_module.layers[0].self_attn.scaling)
        self.position.fill_(position)
        if self.graph is None:
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for i in range(2):
                    self.cache.plan_decode(i)
                    self.compute()
            stream.synchronize()
            self.cache.step.zero_()
            self.position.fill_(position)
            self.cache.plan_decode(0)
            self.graph = torch.cuda.CUDAGraph()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.graph(self.graph, stream=stream):
                self.compute()
            torch.cuda.current_stream().wait_stream(stream)
            torch.cuda.synchronize()
            self.cache.step.zero_()
            self.position.fill_(position)

    def decode(self, token):
        if os.environ.get("LOOPZIP_DEBUG_MEMORY") == "1":
            step = int(self.cache.step.item())
            for i, l in enumerate(self.cache.layers):
                assert l.length + step < l.capacity, (i, l.length, step, l.capacity)
        self.token.copy_(token.reshape(1))
        self.graph.replay()
        return self.output
