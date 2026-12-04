"""SGLang scheduler and sampler with recurrent native RadixAttention/FlashInfer KV."""

import torch
import os
from torch import nn
from loopzip.backends.runtime import ServingRuntime

os.environ["SGLANG_EXTERNAL_MODEL_PACKAGE"] = "loopzip.backends.sglang_plugin"


class LoopZipSGLang(nn.Module):
    def __init__(self, config, quant_config=None, prefix=""):
        super().__init__()
        self.config = config
        self.runtime = ServingRuntime()
        self.model = self.runtime.model

    @torch.no_grad()
    def forward(
        self,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        get_embedding=False,
        **kwargs,
    ):
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput

        assert not get_embedding
        assert forward_batch.batch_size == 1, (
            "Only one active LoopVL request is supported"
        )
        logits = self.runtime.forward(input_ids, positions)
        return LogitsProcessorOutput(next_token_logits=logits.float())

    def load_weights(self, weights):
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


EntryClass = LoopZipSGLang
