"""Release unused encoder history while keeping native cache-update arithmetic.

The image encoder visits every physical layer once. Its returned KV cache and
all intermediate hidden states are unused by LoopZip. Retain the native empty
cat operations (including their contiguous layouts), but do not hold previous
layers' KV tensors live until the end of image encoding.
"""

import types
import torch
from transformers.cache_utils import DynamicCache


class TransientVisionCache(DynamicCache):
    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        empty_key = torch.tensor([], dtype=key_states.dtype, device=key_states.device)
        empty_value = torch.tensor([], dtype=key_states.dtype, device=key_states.device)
        return (
            torch.cat([empty_key, key_states], dim=-2),
            torch.cat([empty_value, value_states], dim=-2),
        )


def forward(self, pixel_values, grid_sizes, merge_sizes=None):
    hidden_states = self.embeddings(pixel_values)
    encoder_output = self.encoder(
        inputs_embeds=hidden_states[None, ...],
        grid_sizes=grid_sizes,
        merge_sizes=merge_sizes,
        output_hidden_states=False,
        past_key_values=TransientVisionCache(),
    )
    hidden_states = encoder_output.last_hidden_state.squeeze(0)
    hidden_states_chunks = hidden_states.split(grid_sizes.prod(dim=1).tolist(), dim=0)
    outputs = []
    for hidden_states, grid_size, merge_size in zip(
        hidden_states_chunks, grid_sizes, merge_sizes
    ):
        c = hidden_states.shape[-1]
        hidden_states = hidden_states.view(
            grid_size[0],
            grid_size[1] // merge_size,
            grid_size[2] // merge_size,
            merge_size,
            merge_size,
            c,
        ).permute(0, 1, 3, 2, 4, 5)
        hidden_states = hidden_states.reshape(
            grid_size[0], grid_size[1], grid_size[2], c
        ).permute(0, 3, 1, 2)
        hidden_states = torch.nn.functional.interpolate(
            hidden_states,
            size=(grid_size[1] // merge_size, grid_size[2] // merge_size),
            mode="bilinear",
        )
        hidden_states = hidden_states.permute(0, 2, 3, 1).view(-1, c)
        outputs.append(hidden_states)
    return torch.cat(outputs, dim=0)


def enable(runner):
    original_encode = runner.encode

    def encode(batch, need_attention):
        model = runner.model.vision_encoder.model
        original_forward = model.forward
        model.forward = types.MethodType(forward, model)
        try:
            return original_encode(batch, need_attention)
        finally:
            model.forward = original_forward

    runner.encode = encode
    return runner
