"""Synchronous image inference with the vLLM and SGLang generation engines."""

from dataclasses import asdict
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter
from uuid import uuid4

from ..pipeline import Generation


def checkpoint_view(directory, snapshot, framework):
    """Describe the custom engine model while retaining the original weights."""
    raw = json.loads((snapshot / "config.json").read_text())
    config = dict(raw["text_config"])
    arch = "LoopZipVLLM" if framework == "vllm" else "LoopZipSGLang"
    config.update(
        model_type="llama",
        architectures=[arch],
        num_hidden_layers=1,
        max_position_embeddings=16384,
        torch_dtype="bfloat16",
        hidden_size=128,
        num_attention_heads=1,
        num_key_value_heads=1,
        head_dim=128,
        rope_scaling=None,
        rope_parameters=None,
    )
    directory.mkdir()
    (directory / "config.json").write_text(json.dumps(config))
    for source in snapshot.iterdir():
        if source.is_file() and source.name != "config.json":
            (directory / source.name).symlink_to(source)
    return directory


class ServingPipeline:
    def __init__(self, snapshot, config, framework, device):
        if device not in ("cuda", "cuda:0"):
            raise ValueError(
                "Choose a single GPU with CUDA_VISIBLE_DEVICES and use cuda:0"
            )
        from ..models.loopvl.modeling_loopvl import (
            read_config,
            load_tokenizer_and_processor,
        )

        self.framework = framework
        self.snapshot = snapshot
        _, self.model_config = read_config(snapshot)
        self.tokenizer, self.processor = load_tokenizer_and_processor(
            snapshot, self.model_config
        )
        self.default_cap = self.model_config.vision.max_visual_tokens
        self.lock = Lock()
        self.temp = TemporaryDirectory(prefix="loopzip-")
        self.control = Path(self.temp.name)
        self.environment = {}
        self.engine = None
        try:
            view = checkpoint_view(self.control / "checkpoint", snapshot, framework)
            (self.control / "settings.json").write_text(
                json.dumps(
                    dict(
                        framework=framework,
                        config=asdict(config),
                        snapshot=str(snapshot),
                    ),
                )
            )
            self._setenv("LOOPZIP_SERVER_STATE", str(self.control))
            if framework == "vllm":
                self._init_vllm(view)
            else:
                self._init_sglang(view)
        except BaseException:
            self.close()
            raise

    def _setenv(self, name, value):
        self.environment.setdefault(name, os.environ.get(name))
        os.environ[name] = value

    def _init_vllm(self, view):
        self._setenv("VLLM_USE_MODELSCOPE", "False")
        self._setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
        from vllm import LLM
        from .vllm_model import register

        register()
        self.engine = LLM(
            model=str(view),
            tokenizer=str(self.snapshot),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            enforce_eager=True,
            max_model_len=16384,
            max_num_seqs=1,
            max_num_batched_tokens=16384,
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            gpu_memory_utilization=0.35,
            disable_log_stats=True,
            async_scheduling=False,
        )

    def _init_sglang(self, view):
        from importlib.util import find_spec

        self._setenv("SGLANG_EXTERNAL_MODEL_PACKAGE", "loopzip.backends.sglang_plugin")
        package = find_spec("sglang")
        if package is None or not package.submodule_search_locations:
            raise ImportError("Install the SGLang engine in this environment")
        model_modules = (
            Path(next(iter(package.submodule_search_locations))) / "srt" / "models"
        )
        builtin_names = [
            path.stem
            for path in model_modules.glob("*.py")
            if path.stem not in ("model", "__init__")
        ]
        self._setenv("SGLANG_DISABLED_MODEL_ARCHS", ",".join(builtin_names))
        from sglang.srt.entrypoints.engine import Engine

        self.engine = Engine(
            model_path=str(view),
            tokenizer_path=str(self.snapshot),
            skip_tokenizer_init=True,
            dtype="bfloat16",
            tp_size=1,
            context_length=16384,
            max_running_requests=1,
            max_total_tokens=16384,
            mem_fraction_static=0.35,
            chunked_prefill_size=-1,
            disable_radix_cache=True,
            disable_cuda_graph=True,
            disable_overlap_schedule=True,
            attention_backend="torch_native",
            sampling_backend="pytorch",
            log_level="warning",
        )

    def generate(
        self,
        image,
        prompt,
        *,
        max_new_tokens=32,
        max_visual_tokens=None,
        min_pixels=None,
        temperature=0.0,
        top_p=0.95,
        seed=0,
        ignore_eos=False,
    ):
        if max_new_tokens < 1 or temperature < 0 or not 0 < top_p <= 1:
            raise ValueError("Invalid generation settings")
        if min_pixels is not None:
            raise ValueError("min_pixels applies only to the SenseNova processor")
        import torch
        from ..models.loopvl.hrm_penguin.inference import build_inference_batch
        from ..models.loopvl.modeling_loopvl import load_image_processor

        with self.lock:
            start = perf_counter()
            processor = self.processor
            if max_visual_tokens is not None and max_visual_tokens != self.default_cap:
                processor = load_image_processor(
                    self.snapshot, self.model_config, visual_cap=max_visual_tokens
                )
            batch = build_inference_batch(
                self.tokenizer, processor, image, prompt, self.model_config, "cpu"
            )
            ids = batch["input_ids"][0].tolist()
            if len(ids) + max_new_tokens > 16384:
                raise ValueError(
                    "Prompt and output exceed the serving context length of 16384"
                )
            torch.save(batch, self.control / "batch.pt")
            nonce = uuid4().hex
            manifest = self.control / "request.json"
            manifest.write_text(
                json.dumps(dict(nonce=nonce, max_new_tokens=max_new_tokens))
            )
            try:
                eos = self.tokenizer.eos_token_id
                stops = [eos] if eos is not None and not ignore_eos else None
                if self.framework == "vllm":
                    from vllm import SamplingParams

                    params = SamplingParams(
                        temperature=temperature,
                        top_p=top_p,
                        top_k=-1,
                        seed=seed,
                        max_tokens=max_new_tokens,
                        ignore_eos=ignore_eos,
                        stop_token_ids=stops,
                        detokenize=False,
                    )
                    results = self.engine.generate(
                        [{"prompt_token_ids": ids}], params, use_tqdm=False
                    )
                    tokens = list(results[0].outputs[0].token_ids)
                else:
                    params = dict(
                        temperature=temperature,
                        top_p=top_p,
                        top_k=-1,
                        sampling_seed=seed,
                        max_new_tokens=max_new_tokens,
                        ignore_eos=ignore_eos,
                        stop_token_ids=stops,
                    )
                    tokens = self.engine.generate(
                        input_ids=ids, sampling_params=params
                    )["output_ids"]
            finally:
                manifest.unlink(missing_ok=True)
            result = json.loads((self.control / "result.json").read_text())
            if result["nonce"] != nonce:
                raise RuntimeError(
                    "The engine did not return diagnostics for this request"
                )
            stats = result["stats"]
            text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
            stats["end_to_end_seconds"] = perf_counter() - start
            return Generation(text, tokens, stats)

    def close(self):
        try:
            if self.engine is not None:
                if self.framework == "sglang":
                    self.engine.shutdown()
                else:
                    engine = getattr(self.engine, "llm_engine", None)
                    core = getattr(engine, "engine_core", None)
                    if hasattr(core, "shutdown"):
                        core.shutdown()
        finally:
            self.engine = None
            for key, value in self.environment.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
            self.temp.cleanup()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
