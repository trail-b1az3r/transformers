# Copyright 2026 HyperNix contributors and The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Transformers wrappers for the HyperNix 0xV3 architecture family."""

import torch
import torch.nn.functional as F
from torch import nn

from ...generation import GenerationMixin
from ...modeling_outputs import CausalLMOutputWithPast
from ...modeling_utils import PreTrainedModel
from .configuration_hypernix0xv3 import HyperNix0xV3Config
from .modeling_core_v3 import HyperNix0xV3Config as CoreV3Config
from .modeling_core_v3 import HyperNix0xV3Model as CoreV3Model
from .modeling_core_v32 import HyperNix0xV32Config as CoreV32Config
from .modeling_core_v32 import HyperNix0xV32Model as CoreV32Model


class HyperNix0xV3PreTrainedModel(PreTrainedModel):
    config_class = HyperNix0xV3Config
    base_model_prefix = ""
    supports_gradient_checkpointing = False
    _supports_cache_class = False
    _supports_static_cache = False
    _no_split_modules = []

    def _init_weights(self, module):
        # The vendored HyperNix core performs its own architecture-specific
        # initialization. PreTrainedModel's post_init must not overwrite it.
        return


class HyperNix0xV3ForCausalLM(HyperNix0xV3PreTrainedModel, GenerationMixin):
    """Causal LM wrapper with state-dict names matching HyperNix checkpoints.

    V3-3 deliberately runs the exact V3-2 forward path here. The current
    Transformers implementation does not claim to apply TurboQuant KV-cache
    compression; generation recomputes the retained full input sequence.
    """

    _tied_weights_keys = {"lm_head.weight": "embed.weight"}

    def __init__(self, config: HyperNix0xV3Config):
        super().__init__(config)
        if config.arch == "hypernix0x-v3":
            core_config = CoreV3Config.from_dict(config.to_dict())
            core = CoreV3Model(core_config)
        else:
            core_config = CoreV32Config.from_dict(config.to_dict())
            core = CoreV32Model(core_config)

        # Register the core's modules directly on this PreTrainedModel.
        # This preserves HyperNix's original state-dict keys (embed.weight,
        # blocks.N.*, prelude.N.*, core.N.*, etc.) for from_pretrained().
        object.__setattr__(self, "_hypernix_core", core)
        for name, module in core._modules.items():
            setattr(self, name, module)
        for name, parameter in core._parameters.items():
            if parameter is not None:
                self.register_parameter(name, parameter)
        for name, buffer in core._buffers.items():
            if buffer is not None:
                self.register_buffer(name, buffer)
        self.post_init()
        self.tie_weights()

    def tie_weights(self):
        if getattr(self.config, "tie_embeddings", self.config.tie_word_embeddings):
            self.lm_head.weight = self.embed.weight

    def get_input_embeddings(self):
        return self.embed

    def set_input_embeddings(self, value):
        self.embed = value
        self._hypernix_core.embed = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, value):
        self.lm_head = value
        self._hypernix_core.lm_head = value

    def prepare_inputs_for_generation(self, input_ids, past_key_values=None, attention_mask=None, **kwargs):
        if past_key_values is not None:
            raise ValueError("HyperNix Transformers integration currently uses full-sequence decoding, not past_key_values.")
        return {"input_ids": input_ids, "attention_mask": attention_mask, "use_cache": False}

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
        return_dict=None,
        loops=None,
        **kwargs,
    ):
        if input_ids is None:
            raise ValueError("HyperNix 0xV3 currently requires input_ids; inputs_embeds are not supported.")
        if inputs_embeds is not None:
            raise ValueError("HyperNix 0xV3 currently requires input_ids; inputs_embeds are not supported.")
        if past_key_values is not None or use_cache:
            raise ValueError("This Transformers backend does not implement the V3-3 TurboQuant KV cache.")
        if attention_mask is not None and not bool(torch.all(attention_mask != 0)):
            raise ValueError("Padded attention masks are not supported yet; pass unpadded sequences.")
        if output_attentions or output_hidden_states:
            raise ValueError("HyperNix 0xV3 does not currently expose attention or hidden-state traces.")
        self._hypernix_core.training = self.training
        if self.config.arch == "hypernix0x-v3":
            logits = self._hypernix_core(input_ids)
        else:
            logits = self._hypernix_core(input_ids, loops=loops)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous().float()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )
        if return_dict is False:
            return (loss, logits) if loss is not None else (logits,)
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=None,
            hidden_states=None,
            attentions=None,
        )


__all__ = ["HyperNix0xV3Config", "HyperNix0xV3PreTrainedModel", "HyperNix0xV3ForCausalLM"]
