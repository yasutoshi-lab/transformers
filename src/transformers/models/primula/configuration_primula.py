# Copyright 2026 yasutoshi-lab and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Primula model configuration.

Primula は Distyly（二型花）構成の Looped Transformer（設計書 v2.1 §2）。
Rosette（Prelude）→ Scape（重みを共有した Core を R 回）→ Corolla（Coda）の 3 部骨格に、次の独自要素を持つ。

* Distylous Loop: 奇数回目（pin）は全文脈、偶数回目（thrum）は窓 `thrum_window` の causal attention
* Pollination Attention: 各ループの Query は、直前の別の型のループが作った K/V を読む（自分の K/V は読まない）
* Corolla Readout: 最後の pin と最後の thrum の状態を和と差に分けて読み出す

代理実験（設計書 §3.5）の各アームは、次の設定の組み合わせで表す。

| アーム | scape_layers | type_params | thrum_window | pollination | readout |
|---|---|---|---|---|---|
| A | 0（dense） | — | — | — | — |
| B / I | >0 | False | None | False | "last" |
| C | >0 | True | None | False | "last" |
| D | >0 | True | 128 | False | "last" |
| E | >0 | True | 1024 | False | "last" |
| F | >0 | True | 128 | True | "last" |
| G | >0 | True | 128 | True | "corolla" |
| H | >0 | True | 128 | True | "mean" |
"""

from huggingface_hub.dataclasses import strict

from ...configuration_utils import PreTrainedConfig
from ...utils import auto_docstring


READOUT_MODES = ("last", "mean", "corolla")


@auto_docstring(checkpoint="yasutoshi-lab/primula-2b")
@strict
class PrimulaConfig(PreTrainedConfig):
    r"""
    rosette_layers (`int`, *optional*, defaults to 6):
        Number of Prelude (Rosette) layers.
    scape_layers (`int`, *optional*, defaults to 24):
        Number of weight-shared Core (Scape) layers applied `num_loops` times. 0 builds the non-looped dense
        baseline (arm A): only Rosette and Corolla are used.
    corolla_layers (`int`, *optional*, defaults to 6):
        Number of Coda (Corolla) layers.
    num_loops (`int`, *optional*, defaults to 2):
        Default number of Scape loops R used when `forward` is called without `num_loops`. Must be >= 2.
    tbptt_loops (`int`, *optional*, defaults to 2):
        Number of final loops that receive gradients (truncated BPTT). Earlier loops run without autograd and
        hand over their detached final state (and, with Pollination, their projected K/V).
    thrum_window (`int`, *optional*, defaults to 128):
        Sliding-window size of thrum (even) loops. `None` makes every loop full-context (arms B / C).
    pollination (`bool`, *optional*, defaults to `True`):
        Pollination Attention: loop r reads the K/V made by loop r-1 (loop 1 reads the Rosette pollen).
    type_params (`bool`, *optional*, defaults to `True`):
        Give pin and thrum their own norm scales and head-gate biases. False shares them (arm B).
    readout (`str`, *optional*, defaults to `"corolla"`):
        "last" (RMSNorm of the last state, projected), "mean" (mean of last pin / thrum, arm H) or
        "corolla" (`W_m m + W_d d`, arm G).
    gated_norm_rank (`int`, *optional*, defaults to 256):
        Bottleneck of the low-rank element-wise sigmoid gate of GatedNorm (Scape pre-norms only).
    gated_norm_bias_init (`float`, *optional*, defaults to 4.0):
        Initial bias of the GatedNorm gate (`sigmoid(4) ~= 0.98`, i.e. almost open).
    swiglu_limit (`float`, *optional*, defaults to 10.0):
        Clamp of the SwiGLU activations (gate: upper side only, up: both sides), as in DeepSeek-V4.1.
    partial_rotary_factor (`float`, *optional*, defaults to 0.25):
        Fraction of `head_dim` that receives RoPE (the leading dims).
    rope_theta (`float`, *optional*, defaults to 1e7):
        RoPE base.
    injection_delta_init (`float`, *optional*, defaults to 0.0):
        Raw value of the injection step size; `softplus(0) ~= 0.69`.
    inference_seed (`int`, *optional*, defaults to 0):
        Seed of the random initial state h_0 when the caller does not pass `loop_seed`.
    residual_init_scale (`bool`, *optional*, defaults to `True`):
        Scale the init std of `o_proj` / `down_proj` by `1 / sqrt(2 * num_unique_layers)`.
    attn_backend (`str`, *optional*, defaults to `"sdpa"`):
        "sdpa" (dense boolean mask, reference) or "flex" (FlexAttention block mask).

    ```python
    >>> from transformers import PrimulaConfig, PrimulaForCausalLM

    >>> configuration = PrimulaConfig()  # Primula-2B (arm G)
    >>> model = PrimulaForCausalLM(configuration)
    ```
    """

    model_type = "primula"
    keys_to_ignore_at_inference = ["past_key_values"]

    vocab_size: int = 131_072
    hidden_size: int = 2_048
    intermediate_size: int = 6_144
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    head_dim: int = 128
    rosette_layers: int = 6
    scape_layers: int = 24
    corolla_layers: int = 6
    num_loops: int = 2
    tbptt_loops: int = 2
    thrum_window: int | None = 128
    pollination: bool = True
    type_params: bool = True
    readout: str = "corolla"
    gated_norm_rank: int = 256
    gated_norm_bias_init: float = 4.0
    swiglu_limit: float = 10.0
    partial_rotary_factor: float = 0.25
    rope_theta: float = 1.0e7
    max_position_embeddings: int = 16_384
    rms_norm_eps: float = 1e-6
    initializer_range: float = 0.02
    injection_delta_init: float = 0.0
    inference_seed: int = 0
    residual_init_scale: bool = True
    attn_backend: str = "sdpa"
    tie_word_embeddings: bool = True
    use_cache: bool = True
    pad_token_id: int | None = None
    bos_token_id: int | None = None
    eos_token_id: int | list[int] | None = None

    def __post_init__(self, **kwargs):
        if self.readout not in READOUT_MODES:
            raise ValueError(f"readout must be one of {READOUT_MODES}, got {self.readout!r}")
        if self.scape_layers > 0 and self.num_loops < 2:
            raise ValueError("num_loops must be >= 2 (Corolla needs both a pin and a thrum)")
        if self.tbptt_loops < 1:
            raise ValueError("tbptt_loops must be >= 1")
        if self.num_attention_heads % self.num_key_value_heads:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads")
        if self.attn_backend not in ("sdpa", "flex"):
            raise ValueError(f"attn_backend must be 'sdpa' or 'flex', got {self.attn_backend!r}")
        super().__post_init__(**kwargs)

    @property
    def num_hidden_layers(self) -> int:
        """Number of unique (weight-distinct) layers."""
        return self.rosette_layers + self.scape_layers + self.corolla_layers

    @property
    def rotary_dim(self) -> int:
        """Number of leading head dims that receive RoPE (even)."""
        return int(self.head_dim * self.partial_rotary_factor) // 2 * 2


__all__ = ["PrimulaConfig"]
