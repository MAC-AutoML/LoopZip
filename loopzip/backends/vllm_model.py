"""vLLM scheduler and sampler with recurrent native paged KV; external allocator disabled."""

import torch
from torch import nn
from loopzip.backends.runtime import ServingRuntime


class LoopZipVLLM(nn.Module):
    is_attention_free = True

    def __init__(self, *, vllm_config, prefix=""):
        super().__init__()
        self.runtime = ServingRuntime()
        self.model = self.runtime.model
        self.last_logits = None

    def get_input_embeddings(self, input_ids):
        return self.model.language_model.get_input_embeddings()(input_ids)

    def embed_input_ids(self, input_ids):
        return self.get_input_embeddings(input_ids)

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        intermediate_tensors=None,
        inputs_embeds=None,
        **kwargs,
    ):
        self.last_logits = self.runtime.forward(input_ids, positions)
        return torch.empty(
            (input_ids.shape[0], 1), dtype=torch.bfloat16, device=input_ids.device
        )

    def compute_logits(self, hidden_states, sampling_metadata=None):
        return self.last_logits.float()

    def load_weights(self, weights):
        # The original checked loader has already loaded every mixed-dtype
        # parameter. Consume and verify the engine's duplicate weight stream.
        expected = self.model.state_dict()
        seen = set()
        for name, value in weights:
            assert name in expected, name
            assert (
                value.shape == expected[name].shape
                and value.dtype == expected[name].dtype
            ), name
            seen.add(name)
        assert seen == set(expected), "Incomplete serving-engine checkpoint"
        return set(dict(self.named_parameters()))


def register():
    from vllm import ModelRegistry

    ModelRegistry.register_model("LoopZipVLLM", LoopZipVLLM)
