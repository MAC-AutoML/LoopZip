"""Native paged KV/attention for LoopVL's 128 unequal recurrent slots."""

from types import SimpleNamespace
import weakref
import os
import torch


class Layer:
    def __init__(self, owner):
        self.owner = weakref.proxy(owner)
        self.key_length = self.value_length = 0
        self.is_initialized = False
        self.store = None

    @property
    def length(self):
        return self.key_length

    @length.setter
    def length(self, value):
        self.key_length = self.value_length = value

    def initialize(self, key):
        _, self.heads, n, self.dim = key.shape
        needed = n + self.owner.reserve_tokens + self.owner.kernel_guard
        self.capacity = (
            ((needed + 15) // 16) * 16 if self.owner.framework == "vllm" else needed
        )
        device, dtype = key.device, key.dtype
        self.locations = torch.arange(self.capacity, device=device, dtype=torch.int64)
        self.prefix = torch.zeros(1, device=device, dtype=torch.int64)
        self.live = torch.zeros(1, device=device, dtype=torch.int32)
        if self.owner.framework == "vllm":
            self.k = torch.empty(
                (self.capacity // 16, 16, self.heads, self.dim),
                device=device,
                dtype=dtype,
            )
            self.v = torch.empty_like(self.k)
            self.flat_k = self.k.view(self.capacity, self.heads, self.dim)
            self.flat_v = self.v.view_as(self.flat_k)
            self.block_table = torch.arange(
                self.capacity // 16, device=device, dtype=torch.int32
            ).view(1, -1)
            self.scale = torch.ones((), device=device, dtype=torch.float32)
        else:
            from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool

            self.store = MHATokenToKVPool(
                size=self.capacity,
                page_size=1,
                dtype=dtype,
                head_num=self.heads,
                head_dim=self.dim,
                layer_num=1,
                device=str(device),
                enable_memory_saver=False,
            )
            self.k = self.store.get_key_buffer(0)
            self.v = self.store.get_value_buffer(0)
            self.flat_k = self.k[1:]
            self.flat_v = self.v[1:]
            self.locations = self.locations + 1
        self.is_initialized = True

    @property
    def keys(self):
        return (
            None
            if not self.is_initialized
            else self.flat_k[: self.length].transpose(0, 1).unsqueeze(0)
        )

    @keys.setter
    def keys(self, x):
        assert x.shape[-2] + 32 <= self.capacity
        self.key_length = x.shape[-2]
        self.flat_k[: self.key_length].copy_(x[0].transpose(0, 1))

    @property
    def values(self):
        return (
            None
            if not self.is_initialized
            else self.flat_v[: self.value_length].transpose(0, 1).unsqueeze(0)
        )

    @values.setter
    def values(self, x):
        self.value_length = x.shape[-2]
        self.flat_v[: self.value_length].copy_(x[0].transpose(0, 1))

    def write(self, key, value, locations):
        k = key[0].transpose(0, 1).contiguous()
        v = value[0].transpose(0, 1).contiguous()
        if self.owner.framework == "vllm":
            from vllm import _custom_ops

            _custom_ops.reshape_and_cache_flash(
                k, v, self.k, self.v, locations, "auto", self.scale, self.scale
            )
        else:
            self.store.set_kv_buffer(
                SimpleNamespace(
                    layer_id=0,
                    k_scale=None,
                    v_scale=None,
                    k_scale_float=1.0,
                    v_scale_float=1.0,
                ),
                locations,
                k,
                v,
            )

    def update(self, key, value):
        if not self.is_initialized:
            self.initialize(key)
        if not self.owner.decoding:
            assert self.length == 0
            n = key.shape[-2]
            assert (
                n + self.owner.output_tokens + self.owner.kernel_guard <= self.capacity
            ), (n, self.capacity)
            self.write(key, value, self.locations[:n])
            self.length = n
        else:
            index = self.prefix + self.owner.step
            locations = index if self.owner.framework == "vllm" else index + 1
            self.write(key, value, locations)
            self.live.copy_(index + 1)
        return self.keys, self.values

    def get_seq_length(self):
        return self.length

    def get_mask_sizes(self, q):
        return self.length + q, 0


class FlashInferRadixBackend:
    """SGLang RadixAttention dispatch using its native pool and FlashInfer."""

    def __init__(self, owner):
        self.owner = weakref.proxy(owner)

    def forward(self, q, k, v, layer, forward_batch, save_kv_cache=True, **kwargs):
        assert k is None and v is None  # Native pool writes were done by Cache.update.
        cache = self.owner
        slot = cache.active
        wrapper, indptr, _, _, _ = cache.decode_groups[slot.decode_group]
        indptr[1:].copy_(slot.live)
        out = wrapper.run(
            q.view(1, slot.heads, slot.dim),
            (
                slot.k.view(-1, 1, slot.heads, slot.dim),
                slot.v.view(-1, 1, slot.heads, slot.dim),
            ),
        )
        return out.reshape(1, -1)


class Cache:
    def __init__(self, config, framework):
        self.framework = framework
        self.reserve_tokens = 240
        self.arena = None
        self.frontend = False

        self.decoding = False
        self.layers = [Layer(self) for _ in range(config.num_hidden_layers)]
        self.step = torch.zeros(1, device="cuda", dtype=torch.int64)
        self.cu_q = torch.tensor([0, 1], device="cuda", dtype=torch.int32)
        self.active = None
        self.decode_wrapper = None
        self.triton_out = None
        self.decode_backend = os.environ.get("LOOPZIP_VLLM_DECODE_BACKEND", "triton")
        # Native noncausal Triton computes up to 15 padded query rows before
        # masking. Its KV loads need this real, finite tail (BLOCK_M=16).
        # A cached single query is the final sequence token. Causal decode
        # sees every KV token and avoids noncausal padded-query overreads.
        self.kernel_guard = 0
        if framework == "vllm":
            from vllm.vllm_flash_attn import flash_attn_varlen_func

            self.flash = flash_attn_varlen_func
        else:
            from sglang.srt.layers.radix_attention import RadixAttention
            from sglang.srt.model_executor.forward_batch_info import ForwardMode

            self.radix_type = RadixAttention
            self.radix_backend = FlashInferRadixBackend(self)
            self.forward_batch = SimpleNamespace(
                forward_mode=ForwardMode.DECODE, attn_backend=self.radix_backend
            )

    def reset(self):
        self.decoding = False
        self.step.zero_()
        self.frontend = True
        for l in self.layers:
            l.length = 0

    def update(self, key, value, layer_idx, cache_kwargs=None):
        self.frontend = False
        self.active = self.layers[layer_idx]
        result = self.active.update(key, value)
        if not self.decoding and hasattr(self, "trace"):
            self.trace.mark(f"kv_slot_{layer_idx}")
        return result

    def compact_storage(self):
        """One stable arena before decode capture; all old request KV is dead at reset.

        Native vLLM/SGLang buffer layouts and pointer metadata are retained. The
        same bytes can hold frontend scratch before the first prefix KV write.
        """
        if self.arena is not None:
            return
        total = sum(l.k.nbytes + l.v.nbytes for l in self.layers)
        self.arena = torch.empty(total, device="cuda", dtype=torch.uint8)
        offset = 0
        for l in self.layers:
            for name in ("k", "v"):
                old = getattr(l, name)
                view = (
                    self.arena[offset : offset + old.nbytes]
                    .view(old.dtype)
                    .view_as(old)
                )
                view.copy_(old)
                setattr(l, name, view)
                offset += old.nbytes
            if self.framework == "vllm":
                l.flat_k = l.k.view(l.capacity, l.heads, l.dim)
                l.flat_v = l.v.view_as(l.flat_k)
            else:
                l.flat_k = l.k[1:]
                l.flat_v = l.v[1:]
                l.store.k_buffer = [l.k]
                l.store.v_buffer = [l.v]
                l.store.k_data_ptrs.fill_(l.k.data_ptr())
                l.store.v_data_ptrs.fill_(l.v.data_ptr())
                l.store.data_ptrs[:1].copy_(l.store.k_data_ptrs)
                l.store.data_ptrs[1:].copy_(l.store.v_data_ptrs)
        assert offset == total

    def frontend_scratch(self, shape, dtype, offset=0):
        if self.arena is None:
            return None
        assert (
            self.frontend
            and not self.decoding
            and all(l.length == 0 for l in self.layers)
        )
        n = 1
        for dim in shape:
            n *= dim
        size = n * dtype.itemsize
        if offset + size > self.arena.numel():
            return None
        return self.arena[offset : offset + size].view(dtype).view(shape)

    def get_seq_length(self, layer_idx=0):
        return self.layers[layer_idx].get_seq_length()

    def get_mask_sizes(self, q, layer_idx=0):
        return self.layers[layer_idx].get_mask_sizes(q)

    @property
    def is_initialized(self):
        return all(l.is_initialized for l in self.layers)

    def ready(self, scale):
        for l in self.layers:
            l.prefix.fill_(l.length)
            if self.kernel_guard:
                l.flat_k[l.length :].zero_()
                l.flat_v[l.length :].zero_()
        self.step.zero_()
        self.decoding = True
        if (
            self.framework == "vllm"
            and self.decode_backend == "triton"
            and self.triton_out is None
        ):
            from vllm.v1.attention.ops.triton_unified_attention import unified_attention

            self.unified = unified_attention
            h, d = self.layers[0].heads, self.layers[0].dim
            self.triton_out = torch.empty(
                (1, h, d), device="cuda", dtype=torch.bfloat16
            )
            self.segm_out = torch.empty(
                (1, h, 16, d), device="cuda", dtype=torch.float32
            )
            self.segm_max = torch.empty((1, h, 16), device="cuda", dtype=torch.float32)
            self.segm_sum = torch.empty_like(self.segm_max)
        if self.framework == "sglang" and self.decode_wrapper is None:
            import flashinfer

            if not hasattr(self, "workspace"):
                self.workspace = torch.zeros(
                    (4 if os.environ.get("LOOPZIP_SMALL_WORKSPACE") == "1" else 32)
                    * 1024
                    * 1024,
                    device="cuda",
                    dtype=torch.uint8,
                )
            self.decode_groups = {}
            h, d = self.layers[0].heads, self.layers[0].dim
            for group, length in enumerate(sorted({l.length for l in self.layers})):
                members = [l for l in self.layers if l.length == length]
                capacity = min(l.capacity for l in members)
                for l in members:
                    l.decode_group = group
                indptr = torch.tensor([0, length + 1], device="cuda", dtype=torch.int32)
                indices = torch.arange(
                    1, capacity + 1, device="cuda", dtype=torch.int32
                )
                last_page = torch.ones(1, device="cuda", dtype=torch.int32)
                wrapper = flashinfer.BatchDecodeWithPagedKVCacheWrapper(
                    self.workspace,
                    kv_layout="NHD",
                    use_cuda_graph=True,
                    paged_kv_indptr_buffer=indptr,
                    paged_kv_indices_buffer=indices,
                    paged_kv_last_page_len_buffer=last_page,
                )
                if os.environ.get("LOOPZIP_SMALL_WORKSPACE") == "1":
                    integer_workspace = torch.empty(
                        256 * 1024, device="cuda", dtype=torch.uint8
                    )
                    wrapper.reset_workspace_buffer(self.workspace, integer_workspace)
                cpu_indices = torch.arange(
                    1, capacity + 1, dtype=torch.int32, pin_memory=True
                )
                cpu_indptr = torch.tensor(
                    [0, length + 1], dtype=torch.int32, pin_memory=True
                )
                cpu_last = torch.ones(1, dtype=torch.int32, pin_memory=True)
                self.decode_groups[group] = (
                    wrapper,
                    indptr,
                    cpu_indices,
                    cpu_indptr,
                    cpu_last,
                )
            self.decode_wrapper = True
            self.radix = self.radix_type(h, d, scale, h, layer_id=0)
        if self.framework == "sglang":
            self.plan_decode(0)

    def plan_decode(self, step):
        if self.framework != "sglang":
            return
        for group, (
            wrapper,
            indptr,
            indices,
            cpu_indptr,
            last,
        ) in self.decode_groups.items():
            members = [l for l in self.layers if l.decode_group == group]
            base = members[0].length
            assert all(l.length == base for l in members)
            n = base + step + 1
            cpu_indptr[1] = n
            wrapper.plan(
                cpu_indptr,
                indices[:n],
                last,
                members[0].heads,
                members[0].heads,
                members[0].dim,
                1,
                q_data_type=torch.bfloat16,
                kv_data_type=torch.bfloat16,
                sm_scale=self.radix.scaling,
            )

    def prefill_attention(self, attn, q, k, v, mask, **kw):
        # Only prompt tokens are present, in one bidirectional PrefixLM block.
        if self.framework == "vllm":
            qq = q[0].transpose(0, 1)
            kk = k[0].transpose(0, 1)
            vv = v[0].transpose(0, 1)
            nq, nk = qq.shape[0], kk.shape[0]
            cq = torch.tensor([0, nq], device=q.device, dtype=torch.int32)
            ck = torch.tensor([0, nk], device=q.device, dtype=torch.int32)
            out = self.flash(
                qq,
                kk,
                vv,
                max_seqlen_q=nq,
                cu_seqlens_q=cq,
                max_seqlen_k=nk,
                cu_seqlens_k=ck,
                softmax_scale=kw["scaling"],
                causal=False,
                fa_version=2,
            )
        else:
            import flashinfer

            if not hasattr(self, "prefill_wrapper"):
                self.workspace = torch.zeros(
                    4 * 1024 * 1024, device="cuda", dtype=torch.uint8
                )
                self.prefill_wrapper = flashinfer.BatchPrefillWithRaggedKVCacheWrapper(
                    self.workspace, kv_layout="NHD"
                )
                self.prefill_integer_workspace = torch.empty(
                    256 * 1024, device="cuda", dtype=torch.uint8
                )
                self.prefill_wrapper.reset_workspace_buffer(
                    self.workspace, self.prefill_integer_workspace
                )
                self.prefill_geometry = None
            geometry = (
                q.shape[-2],
                k.shape[-2],
                q.shape[1],
                k.shape[1],
                q.shape[-1],
                kw["scaling"],
            )
            if geometry != self.prefill_geometry:
                nq, nk, h, hk, d, scale = geometry
                self.prefill_wrapper.plan(
                    torch.tensor([0, nq], dtype=torch.int32),
                    torch.tensor([0, nk], dtype=torch.int32),
                    h,
                    hk,
                    d,
                    causal=False,
                    sm_scale=scale,
                    q_data_type=q.dtype,
                    kv_data_type=k.dtype,
                )
                self.prefill_geometry = geometry
            out = self.prefill_wrapper.run(
                q[0].transpose(0, 1), k[0].transpose(0, 1), v[0].transpose(0, 1)
            )
        return out.unsqueeze(0), None

    def decode_attention(self, attn, q, slot):
        self.active = self.layers[slot]
        l = self.active
        if self.framework == "vllm" and self.decode_backend == "triton":
            self.unified(
                q=q[0].transpose(0, 1),
                k=l.k,
                v=l.v,
                out=self.triton_out,
                cu_seqlens_q=self.cu_q,
                max_seqlen_q=1,
                seqused_k=l.live,
                max_seqlen_k=l.capacity,
                softmax_scale=attn.scaling,
                causal=True,
                window_size=(-1, -1),
                block_table=l.block_table,
                softcap=0.0,
                q_descale=None,
                k_descale=None,
                v_descale=None,
                seq_threshold_3D=1,
                num_par_softmax_segments=16,
                softmax_segm_output=self.segm_out,
                softmax_segm_max=self.segm_max,
                softmax_segm_expsum=self.segm_sum,
            )
            return self.triton_out.unsqueeze(0)
        if self.framework == "vllm":
            out = self.flash(
                q[0].transpose(0, 1),
                l.k,
                l.v,
                max_seqlen_q=1,
                cu_seqlens_q=self.cu_q,
                max_seqlen_k=l.capacity,
                seqused_k=l.live,
                block_table=l.block_table,
                softmax_scale=attn.scaling,
                causal=False,
                fa_version=2,
                num_splits=0,
            )
            return out.unsqueeze(0)
        out = self.radix(
            q.transpose(1, 2).reshape(1, -1), None, None, self.forward_batch
        )
        return out.reshape(1, 1, l.heads, l.dim)


class Dispatcher:
    def __init__(self, previous):
        self.previous = previous
        self.cache = None

    def get_interface(self, *args, **kwargs):
        original = self.previous.get_interface(*args, **kwargs)

        def call(attn, q, k, v, mask, **options):
            if self.cache is not None and q.shape[-2] > 1:
                return self.cache.prefill_attention(attn, q, k, v, mask, **options)
            return original(attn, q, k, v, mask, **options)

        return call
