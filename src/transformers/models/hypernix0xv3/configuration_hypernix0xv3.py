# Copyright 2026 HyperNix contributors and The HuggingFace Inc. team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
"""Configuration for HyperNix 0xV3, 0xV3-2 and 0xV3-3."""

from ...configuration_utils import PreTrainedConfig


class HyperNix0xV3Config(PreTrainedConfig):
    """Shared config for the HyperNix 0xV3 architecture family.

    The `arch` field selects the checkpoint layout:
    `hypernix0x-v3`, `hypernix0x-v3-2`, or `hypernix0x-v3-3`.
    V3-3 has V3-2-compatible weights; its TurboQuant KV cache is a runtime
    feature and is not enabled by this Transformers implementation.
    """

    model_type = "hypernix0xv3"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=32000,
        d_model=512,
        n_layers=8,
        n_heads=8,
        n_kv_heads=2,
        head_dim=0,
        d_ff=0,
        max_seq_len=8192,
        rope_theta=500000.0,
        window=256,
        chunk=64,
        max_summaries=0,
        n_slots=16,
        slot_dim=0,
        n_experts=0,
        experts_active=2,
        norm_eps=1e-5,
        dropout=0.0,
        tie_embeddings=True,
        precision="bf16",
        name="hypernix0x-v3-custom",
        arch="hypernix0x-v3",
        n_prelude=2,
        n_core=2,
        n_loops=3,
        n_coda=2,
        max_loops=0,
        loop_exit_threshold=0.0,
        layer_drop=0.1,
        early_exit_weight=0.1,
        skip_cost=1e-3,
        skip_threshold=0.0,
        tool_layer=True,
        tool_token_ids=None,
        tool_threshold=0.5,
        tool_gate_weight=0.1,
        kv_bits=3.0,
        kv_key_quant="mse",
        kv_recent=32,
        kv_qat=0.25,
        kv_seed=0,
        **kwargs,
    ):
        tie_word_embeddings = kwargs.pop("tie_word_embeddings", tie_embeddings)
        super().__init__(
            tie_word_embeddings=tie_word_embeddings,
            use_cache=False,
            **kwargs,
        )
        if arch not in ("hypernix0x-v3", "hypernix0x-v3-2", "hypernix0x-v3-3"):
            raise ValueError(f"unsupported HyperNix architecture: {arch!r}")
        if n_heads < 1 or n_kv_heads < 1 or n_heads % n_kv_heads:
            raise ValueError("n_heads must be divisible by n_kv_heads")
        if not 0 <= float(kv_bits) <= 8:
            raise ValueError("kv_bits must be between 0 and 8")
        if kv_key_quant not in ("mse", "prod"):
            raise ValueError("kv_key_quant must be 'mse' or 'prod'")
        if kv_recent < 1 or not 0 <= float(kv_qat) <= 1:
            raise ValueError("kv_recent must be positive and kv_qat must be in [0, 1]")

        self.vocab_size = int(vocab_size)
        self.d_model = int(d_model)
        self.hidden_size = self.d_model
        self.n_layers = int(n_layers)
        self.num_hidden_layers = self.n_layers
        self.n_heads = int(n_heads)
        self.num_attention_heads = self.n_heads
        self.n_kv_heads = int(n_kv_heads)
        self.num_key_value_heads = self.n_kv_heads
        self.head_dim = int(head_dim)
        self.d_ff = int(d_ff)
        self.intermediate_size = self.d_ff
        self.max_seq_len = int(max_seq_len)
        self.max_position_embeddings = self.max_seq_len
        self.rope_theta = float(rope_theta)
        self.window = int(window)
        self.chunk = int(chunk)
        self.max_summaries = int(max_summaries)
        self.n_slots = int(n_slots)
        self.slot_dim = int(slot_dim)
        self.n_experts = int(n_experts)
        self.experts_active = int(experts_active)
        self.norm_eps = float(norm_eps)
        self.dropout = float(dropout)
        self.tie_embeddings = bool(tie_embeddings)
        self.precision = str(precision)
        self.name = str(name)
        self.arch = arch

        self.n_prelude = int(n_prelude)
        self.n_core = int(n_core)
        self.n_loops = int(n_loops)
        self.n_coda = int(n_coda)
        self.max_loops = int(max_loops)
        self.loop_exit_threshold = float(loop_exit_threshold)
        self.layer_drop = float(layer_drop)
        self.early_exit_weight = float(early_exit_weight)
        self.skip_cost = float(skip_cost)
        self.skip_threshold = float(skip_threshold)
        self.tool_layer = bool(tool_layer)
        self.tool_token_ids = tool_token_ids
        self.tool_threshold = float(tool_threshold)
        self.tool_gate_weight = float(tool_gate_weight)

        self.kv_bits = float(kv_bits)
        self.kv_key_quant = str(kv_key_quant)
        self.kv_recent = int(kv_recent)
        self.kv_qat = float(kv_qat)
        self.kv_seed = int(kv_seed)
        self.use_cache = False

        # Standard HF aliases used by generic tooling.
        self.bos_token_id = self.bos_token_id
        self.eos_token_id = self.eos_token_id
        self.pad_token_id = self.pad_token_id

