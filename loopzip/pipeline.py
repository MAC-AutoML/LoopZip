"""Public image-to-answer entry point for the Transformers adapters."""

from dataclasses import dataclass
from pathlib import Path
import time

from .config import LoopZipConfig

MODELS = ("loopvl", "sensenova")
BACKENDS = ("transformers", "vllm", "sglang")


@dataclass(frozen=True)
class Generation:
    text: str
    token_ids: list[int]
    stats: dict


def token_selector(temperature: float, top_p: float, seed: int, device):
    import torch

    if temperature < 0 or not 0 < top_p <= 1:
        raise ValueError("Use nonnegative temperature and top_p in (0, 1]")
    if temperature == 0:
        return lambda logits: logits.argmax(-1)
    from transformers import TemperatureLogitsWarper, TopPLogitsWarper

    rng = torch.Generator(device=device).manual_seed(seed)
    temperature_warper = TemperatureLogitsWarper(temperature)
    top_p_warper = TopPLogitsWarper(top_p, min_tokens_to_keep=1)

    def sample(logits):
        scores = top_p_warper(None, temperature_warper(None, logits.float()))
        return torch.multinomial(scores.softmax(-1), 1, generator=rng).squeeze(-1)

    return sample


class TransformersPipeline:
    def __init__(self, model: str, snapshot: Path, config: LoopZipConfig, device: str):
        import torch

        self.model_type = model
        self.device = torch.device(device)
        self.config = config
        self.snapshot = snapshot
        if model == "loopvl":
            from .models.loopvl.modeling_loopvl import (
                LoopVLForConditionalGeneration,
                load_tokenizer_and_processor,
            )
            from .models.loopvl.runner import LoopRunner

            self.model = LoopVLForConditionalGeneration.from_pretrained(
                snapshot, device=self.device
            ).eval()
            self.tokenizer, self.processor = load_tokenizer_and_processor(
                snapshot, self.model.config
            )
            self.runner = LoopRunner(self.model, config)
        else:
            from transformers import AutoModelForCausalLM, AutoProcessor
            from .models.sensenova import SenseNovaAdapter

            self.processor = AutoProcessor.from_pretrained(
                snapshot, trust_remote_code=True, local_files_only=True
            )
            self.tokenizer = self.processor.tokenizer
            self.model = AutoModelForCausalLM.from_pretrained(
                snapshot,
                trust_remote_code=True,
                local_files_only=True,
                dtype=torch.bfloat16,
                device_map={"": str(self.device)},
                attn_implementation="sdpa",
            ).eval()
            layer_plan = list(self.model.model.language_model._loop_plan)
            if layer_plan != list(range(4)) + list(range(4, 28)) * 2 + list(
                range(28, 32)
            ):
                raise ValueError(
                    "Expected the SenseNova-Loop-9B-Preview execution schedule"
                )
            self.runner = SenseNovaAdapter(self.model, config)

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
        import torch

        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        start = time.perf_counter()
        cuda = self.device.type == "cuda"
        if cuda:
            torch.cuda.reset_peak_memory_stats(self.device)
        choose = token_selector(temperature, top_p, seed, self.device)
        with torch.inference_mode():
            if self.model_type == "loopvl":
                tokens, stats = self._generate_loopvl(
                    image, prompt, max_new_tokens, max_visual_tokens, choose, ignore_eos
                )
            else:
                opts = {}
                if min_pixels is not None:
                    opts["min_pixels"] = min_pixels
                if max_visual_tokens is not None:
                    opts["max_pixels"] = max_visual_tokens * 32 * 32
                content = [
                    {"type": "image", "image": image},
                    {"type": "text", "text": prompt},
                ]
                batch = self.processor.apply_chat_template(
                    [{"role": "user", "content": content}],
                    tokenize=True,
                    add_generation_prompt=True,
                    enable_thinking=False,
                    return_dict=True,
                    return_tensors="pt",
                    **opts,
                ).to(self.device)
                tokens, stats = self.runner.generate(
                    batch, max_new_tokens, choose, ignore_eos=ignore_eos
                )
        text = self.tokenizer.decode(tokens, skip_special_tokens=True).strip()
        if cuda:
            torch.cuda.synchronize(self.device)
            stats["peak_allocated_bytes"] = torch.cuda.max_memory_allocated(self.device)
        stats["end_to_end_seconds"] = time.perf_counter() - start
        return Generation(text, tokens, stats)

    def _generate_loopvl(self, image, prompt, budget, visual_cap, choose, ignore_eos):
        from transformers.cache_utils import DynamicCache
        from .models.loopvl.modeling_loopvl import load_image_processor
        from .models.loopvl.hrm_penguin.inference import build_inference_batch

        config = self.model.config
        processor = self.processor
        if visual_cap is not None and visual_cap != config.vision.max_visual_tokens:
            processor = load_image_processor(
                self.snapshot, config, visual_cap=visual_cap
            )
        batch = build_inference_batch(
            self.tokenizer, processor, image, prompt, config, self.device
        )
        cache = DynamicCache(config=self.model.recurrent_model.config)
        logits = self.runner.prefill(batch, cache)
        position = self.runner.text_start + self.runner.instruction_length
        tokens = []
        eos = self.tokenizer.eos_token_id
        for step in range(budget):
            token = choose(logits)
            tokens.append(int(token.item()))
            if (not ignore_eos and tokens[-1] == eos) or step + 1 == budget:
                break
            logits = self.runner.decode_step(token, position + step, cache)
        stats = dict(self.runner.stats)
        stats["cache_slots"] = len(cache.layers)
        return tokens, stats

    def close(self):
        if self.model_type == "sensenova" and self.runner is not None:
            self.runner.close()
        self.runner = self.model = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def load_pipeline(
    model: str, snapshot: Path, config=None, *, backend="transformers", device="cuda:0"
):
    """Load one local snapshot and a LoopZip execution backend."""
    if model not in MODELS or backend not in BACKENDS:
        raise ValueError(f"Expected model in {MODELS} and backend in {BACKENDS}")
    if backend != "transformers" and model != "loopvl":
        raise ValueError(
            "The serving integrations implement the LoopVL-1B architecture"
        )
    snapshot = Path(snapshot).expanduser().resolve()
    if not (snapshot / "config.json").is_file():
        raise FileNotFoundError(f"Snapshot has no config.json: {snapshot}")
    config = config or LoopZipConfig()
    if backend == "transformers":
        return TransformersPipeline(model, snapshot, config, device)
    from .backends.serving import ServingPipeline

    return ServingPipeline(snapshot, config, backend, device)
