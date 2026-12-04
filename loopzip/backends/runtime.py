"""Worker-side LoopVL integration for the two serving engines."""

import importlib
import json
import os
from pathlib import Path
import time

import torch

from ..config import LoopZipConfig
from ..models.loopvl.modeling_loopvl import LoopVLForConditionalGeneration
from ..models.loopvl.runner import LoopRunner
from ..models.loopvl.vision import enable
from .fused_decode import Engine, pack
from .native_attention import Cache, Dispatcher


class ServingRuntime:
    """Own the separate KV slots for each of the 128 recurrent calls."""

    def __init__(self):
        self.control = Path(os.environ["LOOPZIP_SERVER_STATE"])
        settings = json.loads((self.control / "settings.json").read_text())
        self.framework = settings["framework"]
        self.config = LoopZipConfig(**settings["config"])
        previous_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(torch.float32)
            model = LoopVLForConditionalGeneration.from_pretrained(
                settings["snapshot"], device="cuda"
            )
        finally:
            torch.set_default_dtype(previous_dtype)
        self.model = model
        pack(self.model)
        attention = self.model.recurrent_model.L_module.layers[0].self_attn
        self.module = importlib.import_module(type(attention).__module__)
        self.runner = self.cache = self.decoder = None
        self.nonce = None

    def _prefill(self, request, input_ids):
        self.runner = self.cache = self.decoder = None
        device = input_ids.device
        batch = torch.load(
            self.control / "batch.pt", map_location=device, weights_only=True
        )
        if not torch.equal(batch["input_ids"].reshape(-1), input_ids.reshape(-1)):
            raise ValueError("Engine prompt does not match the submitted image batch")

        torch.cuda.reset_peak_memory_stats(device)
        self.runner = LoopRunner(self.model, self.config)
        enable(self.runner)
        cache = Cache(self.runner.rec.config, self.framework)
        cache.output_tokens = max(3, request["max_new_tokens"])
        cache.reserve_tokens = cache.output_tokens + 8
        cache.reset()
        self.cache = cache
        dispatcher = Dispatcher(self.module.ALL_ATTENTION_FUNCTIONS)
        dispatcher.cache = cache
        self.module.ALL_ATTENTION_FUNCTIONS = dispatcher
        started = time.perf_counter()
        try:
            logits = self.runner.prefill(batch, cache)
        finally:
            self.module.ALL_ATTENTION_FUNCTIONS = dispatcher.previous
        position = self.runner.text_start + self.runner.instruction_length
        cache.max_decode_position = position + cache.output_tokens + 3
        self.decoder = Engine(self.runner, cache)
        self.decoder.prepare(position)
        torch.cuda.synchronize(device)
        self.stats = dict(self.runner.stats)
        self.stats["cache_slots"] = len(cache.layers)
        self.stats["prefill_seconds_with_graph_setup"] = time.perf_counter() - started
        self.step = 0
        self.nonce = request["nonce"]
        self._report(device)
        return logits

    def _report(self, device):
        self.stats["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        self.stats["decode_steps"] = self.step
        output = self.control / "result.json"
        scratch = output.with_suffix(".tmp")
        scratch.write_text(
            json.dumps(dict(nonce=self.nonce, stats=self.stats), allow_nan=False)
        )
        scratch.replace(output)

    @torch.inference_mode()
    def forward(self, input_ids, positions):
        manifest = self.control / "request.json"
        if not manifest.exists():
            # This is the engine's own initialization and capacity profiling.
            return torch.zeros(
                (1, self.model.language_model.config.vocab_size),
                device=input_ids.device,
                dtype=torch.bfloat16,
            )
        request = json.loads(manifest.read_text())
        if self.nonce != request["nonce"]:
            return self._prefill(request, input_ids)
        if input_ids.numel() != 1:
            raise ValueError("LoopZip serving requires one active, unchunked request")
        self.cache.plan_decode(self.step)
        logits = self.decoder.decode(input_ids)
        self.step += 1
        # Peak allocation uses allocator counters without synchronizing CUDA.
        self._report(input_ids.device)
        return logits
