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
"""PyTorch Primula model.

Primula は Distyly（二型花）構成の Looped Transformer（設計書 v2.1）。

* 骨格（§2.1）: Rosette（Prelude）→ Scape（重み共有の Core を R 回。奇数回目 pin・偶数回目 thrum）→ Corolla（Coda）
* Distylous Loop（§2.3 ①）: pin は全文脈、thrum は窓 `thrum_window` の causal attention。型ごとに norm の倍率と
  head ゲートのバイアスを持つ
* Pollination Attention（§2.3 ②）: ループ r の Query は、ループ r-1 が自分の型の GatedNorm から射影して渡した K/V を
  読む。r=1 の pin は Rosette の出力 e を thrum の型で正規化して射影した「花粉」を読む
* Corolla Readout（§2.3 ③）: c = W_m m + W_d d（m, d は最後の pin / thrum の正規化済み状態の和と差の半分）

借用部品: ゼロ中心 RMSNorm・GatedNorm・head ごとの sigmoid 出力ゲート・QK-Norm・partial RoPE・SwiGLU の上限・
Parcae 型の縮小的な入力注入・乱数の初期状態・TBPTT。

数値精度（§5.1）: パラメータは fp32 の原本のまま持ち、行列積は呼び出し側の autocast（bf16）に任せる。
残差の流れ・入力注入・正規化は fp32 で計算する。
"""

import math
import zlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from ...modeling_outputs import ModelOutput
from ...modeling_utils import PreTrainedModel
from .configuration_primula import PrimulaConfig


PIN = 0
THRUM = 1


# ---------------------------------------------------------------------------
# Deterministic counter-based randomness (initial state h_0, R sampling)
# ---------------------------------------------------------------------------

_MASK32 = 0xFFFFFFFF


def _hash32(x: torch.Tensor) -> torch.Tensor:
    """Integer hash on int64 tensors holding values in [0, 2**32).

    32 bit の整数ハッシュ。乗数を 2**31 未満にして int64 の積が溢れないようにしている。

    Args:
        x (torch.Tensor): int64 tensor with values in [0, 2**32).

    Returns:
        torch.Tensor: int64 tensor with values in [0, 2**32).
    """
    x = x & _MASK32
    x = ((x ^ (x >> 16)) * 0x7FEB352D) & _MASK32
    x = ((x ^ (x >> 15)) * 0x2C1B3C6D) & _MASK32
    x = ((x ^ (x >> 16)) * 0x297A2D39) & _MASK32
    return x ^ (x >> 15)


def _hash_combine(h: torch.Tensor, v: torch.Tensor | int) -> torch.Tensor:
    return _hash32(h ^ _hash32(torch.as_tensor(v, dtype=torch.int64, device=h.device) & _MASK32))


def make_loop_seed(global_seed: int, step: int, rank: int, micro_step: int, index: int = 0) -> int:
    """Derive the per-sequence seed from training coordinates.

    「グローバルシード・step・rank・micro-step・バッチ内の番号」から系列ごとのシードを決める（設計書 §2.1）。
    一括実行・逐次実行・checkpoint からの再開で同じ値になる。

    Args:
        global_seed (int): Run-level seed.
        step (int): Optimizer step.
        rank (int): Data-parallel rank.
        micro_step (int): Gradient-accumulation micro-step.
        index (int): Index of the sequence inside the micro-batch.

    Returns:
        int: Seed in [0, 2**62).
    """
    h = torch.tensor(0x9E3779B9, dtype=torch.int64)
    for v in (global_seed, global_seed >> 32, step, rank, micro_step, index):
        h = _hash_combine(h, v)
    lo = int(h)
    hi = int(_hash_combine(h, 0x5BD1E995))
    return ((hi & 0x3FFFFFFF) << 32) | lo


def sample_num_loops(seed: int, choices=(2, 3, 4), probs=(0.60, 0.25, 0.15)) -> int:
    """Sample the loop count R of one sequence deterministically from its seed.

    系列のシードから R を決定的にサンプリングする（既定は P(R=2,3,4)=0.60/0.25/0.15、設計書 §2.1）。

    Args:
        seed (int): Sequence seed from `make_loop_seed`.
        choices (tuple[int, ...]): Candidate loop counts.
        probs (tuple[float, ...]): Their probabilities (must sum to 1).

    Returns:
        int: Sampled R.

    Raises:
        ValueError: If `choices` and `probs` differ in length or `probs` does not sum to 1.
    """
    if len(choices) != len(probs) or abs(sum(probs) - 1.0) > 1e-6:
        raise ValueError("choices and probs must have the same length and probs must sum to 1")
    h = _hash_combine(torch.tensor(seed & _MASK32, dtype=torch.int64), (seed >> 32) ^ 0x51ED270B)
    u = (int(h) + 0.5) / 2**32
    acc = 0.0
    for c, p in zip(choices, probs):
        acc += p
        if u < acc:
            return int(c)
    return int(choices[-1])


def initial_state_noise(
    seed: torch.Tensor, doc_index: torch.Tensor, position: torch.Tensor, hidden_size: int
) -> torch.Tensor:
    """Standard-normal initial state h_0 keyed by (seed, document, position, channel).

    初期状態 h_0 を、系列のシード・packing 内の文書番号・文書内の位置・チャネルから決定的に作る（Box-Muller）。
    同じ位置には、一括 prefill でも逐次デコードでも同じ値が出る。

    Args:
        seed (torch.Tensor): `(batch,)` int64 sequence seeds.
        doc_index (torch.Tensor): `(batch, seq)` int64 document ordinal inside the packed row.
        position (torch.Tensor): `(batch, seq)` int64 position inside the document.
        hidden_size (int): Number of channels.

    Returns:
        torch.Tensor: `(batch, seq, hidden_size)` float32 noise.
    """
    dev = position.device
    seed = seed.to(dev, torch.int64)
    base = _hash_combine(_hash32(seed & _MASK32), seed >> 32)[:, None]  # (B, 1)
    base = _hash_combine(base, doc_index.to(torch.int64))
    base = _hash_combine(base, position.to(torch.int64))[..., None]  # (B, T, 1)
    ch = torch.arange(hidden_size, device=dev, dtype=torch.int64)
    h1 = _hash_combine(base, ch * 2)
    h2 = _hash_combine(base, ch * 2 + 1)
    u1 = (h1.double() + 0.5) / 2**32
    u2 = (h2.double() + 0.5) / 2**32
    z = torch.sqrt(-2.0 * torch.log(u1)) * torch.cos(2.0 * math.pi * u2)
    return z.float()


# ---------------------------------------------------------------------------
# Building blocks
# ---------------------------------------------------------------------------


def _hp_dtype(dtype: torch.dtype) -> torch.dtype:
    """High-precision dtype for residuals / norms: float64 stays float64, everything else becomes float32."""
    return torch.float64 if dtype == torch.float64 else torch.float32


def _hp(x: torch.Tensor) -> torch.Tensor:
    """Cast to the high-precision dtype (fp32, or fp64 in fp64 tests)."""
    return x.to(_hp_dtype(x.dtype))


def _lin_in(x: torch.Tensor, linear: nn.Linear) -> torch.Tensor:
    """Cast a (fp32) activation to the weight dtype unless autocast handles it."""
    if torch.is_autocast_enabled(x.device.type):
        return x
    return x.to(linear.weight.dtype)


def _rms(x: torch.Tensor, eps: float) -> torch.Tensor:
    xf = _hp(x)
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


class PrimulaRMSNorm(nn.Module):
    """Zero-centred RMSNorm: `rms(x) * (1 + w)` with `w` initialised to 0.

    ゼロ中心 RMSNorm。保存する w を 0 の近くに置くので、小さな更新が丸めで消えにくい（設計書 §5.1）。
    `num_types` > 1 のときは型ごとに w を持つ（pin / thrum）。出力は fp32（`out_dtype` 指定時はその dtype）。

    Args:
        dim (int): Normalised dimension.
        eps (float): Epsilon.
        num_types (int): Number of type-specific scales.
    """

    def __init__(self, dim: int, eps: float, num_types: int = 1):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(num_types, dim)) if num_types > 1 else nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor, tau: int = 0, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        w = self.weight[tau] if self.weight.dim() == 2 else self.weight
        y = _rms(x, self.eps) * (1.0 + _hp(w))
        return y if out_dtype is None else y.to(out_dtype)


class PrimulaGatedNorm(nn.Module):
    """GatedNorm: zero-centred RMSNorm followed by a low-rank element-wise sigmoid gate.

    GatedNorm（Qwen3.8 の設計論文）。`n = rms(x)(1+w_tau) * sigmoid(W_up SiLU(W_down rms(x)) + b)`。
    W_down は乱数、W_up は 0、b は +4 で初期化し、学習開始時は通常の RMSNorm とほぼ同じにする（設計書 §2.1）。
    ボトルネックの射影とバイアスは pin / thrum で共有し、倍率 w だけ型ごとに持つ。

    Args:
        dim (int): Hidden size.
        rank (int): Bottleneck of the gate.
        eps (float): Epsilon.
        num_types (int): Number of type-specific scales.
    """

    def __init__(self, dim: int, rank: int, eps: float, num_types: int):
        super().__init__()
        self.norm = PrimulaRMSNorm(dim, eps, num_types)
        self.gate_down = nn.Linear(dim, rank, bias=False)
        self.gate_up = nn.Linear(rank, dim, bias=False)
        self.gate_up._zero_init = True
        self.gate_bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor, tau: int = 0) -> torch.Tensor:
        n = self.norm(x, tau)
        r = _rms(x, self.norm.eps)
        g = self.gate_up(F.silu(self.gate_down(_lin_in(r, self.gate_down))))
        return n * torch.sigmoid(_hp(g) + _hp(self.gate_bias))


class PrimulaRotary(nn.Module):
    """Partial RoPE on the leading `rotary_dim` channels of each head.

    partial RoPE（head_dim の先頭 `rotary_dim` 次元だけ回転）。cos / sin は位置から都度作る。

    Args:
        config (PrimulaConfig): Model configuration.
    """

    def __init__(self, config: PrimulaConfig):
        super().__init__()
        self.rotary_dim = config.rotary_dim
        self.theta = float(config.rope_theta)

    def forward(self, position: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(cos, sin)` of shape `(batch, 1, seq, rotary_dim)`.

        周波数は毎回計算する（永続化しないバッファは meta デバイスでの読み込み時に初期化されないため）。
        """
        exps = torch.arange(0, self.rotary_dim, 2, dtype=torch.float64, device=position.device) / self.rotary_dim
        inv_freq = (1.0 / self.theta**exps).float()
        ang = position.float()[..., None] * inv_freq
        ang = torch.cat([ang, ang], dim=-1)[:, None]
        return ang.cos(), ang.sin()


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    r = cos.shape[-1]
    if r == 0:
        return x
    xr, xp = x[..., :r], x[..., r:]
    x1, x2 = xr[..., : r // 2], xr[..., r // 2 :]
    rot = torch.cat([-x2, x1], dim=-1)
    xr = _hp(xr) * cos + _hp(rot) * sin
    return torch.cat([xr.to(x.dtype), xp], dim=-1)


@dataclass
class AttnMeta:
    """Positions / documents of the queries and keys of one forward call.

    1 回の forward で使う Query と Key の位置・文書番号。マスクは (window) ごとにキャッシュする。

    Attributes:
        q_idx: `(batch, q_len)` absolute index of each query inside the row.
        k_idx: `(batch, k_len)` absolute index of each key inside the row.
        q_doc: `(batch, q_len)` document ordinal of each query.
        k_doc: `(batch, k_len)` document ordinal of each key.
        backend: "sdpa" or "flex".
        k_valid: `(batch, k_len)` False for padding keys (None = all valid). A padding query may still attend
            to its own key, so that its row is never empty (an empty row gives NaN, which would then leak
            through `0 * NaN` in the value product). Padding is meant to be on the left: the thrum window counts
            row slots, so padding in the middle of a row would take a place in the window.

    K/V の数が `k_len` より少ない場合（thrum の窓の外を捨てたキャッシュ）は、後ろの位置の K/V とみなして
    `k_idx` などの末尾を使う。
    """

    q_idx: torch.Tensor
    k_idx: torch.Tensor
    q_doc: torch.Tensor
    k_doc: torch.Tensor
    backend: str = "sdpa"
    k_valid: torch.Tensor | None = None

    def __post_init__(self):
        self._masks = {}

    def _keys(self, k_len: int | None):
        """Key-side tensors for the last `k_len` keys (all keys when None)."""
        K = self.k_idx.shape[1]
        n = K if k_len is None else k_len
        if n > K:
            raise ValueError(f"{n} keys given but only {K} key positions are known")
        kv = None if self.k_valid is None else self.k_valid[:, K - n :]
        return self.k_idx[:, K - n :], self.k_doc[:, K - n :], kv

    def sdpa_mask(self, window: int | None, k_len: int | None = None) -> torch.Tensor:
        """Boolean `(batch, 1, q_len, k_len)` mask; True = attend."""
        key = ("sdpa", window, k_len)
        if key not in self._masks:
            k_idx, k_doc, k_valid = self._keys(k_len)
            qi, ki = self.q_idx[:, :, None], k_idx[:, None, :]
            m = (ki <= qi) & (self.q_doc[:, :, None] == k_doc[:, None, :])
            if window is not None:
                m = m & (qi - ki < window)
            if k_valid is not None:
                m = m & (k_valid[:, None, :] | (ki == qi))
            self._masks[key] = m[:, None]
        return self._masks[key]

    def flex_mask(self, window: int | None, k_len: int | None = None):
        """FlexAttention block mask (built lazily, cached per window and key count)."""
        key = ("flex", window, k_len)
        if key not in self._masks:
            from torch.nn.attention.flex_attention import create_block_mask

            k_idx_t, k_doc, k_valid = self._keys(k_len)
            q_idx_t, q_doc = self.q_idx, self.q_doc

            def mask_mod(b, h, q, k):
                qi, ki = q_idx_t[b, q], k_idx_t[b, k]
                ok = (ki <= qi) & (q_doc[b, q] == k_doc[b, k])
                if window is not None:
                    ok = ok & (qi - ki < window)
                if k_valid is not None:
                    ok = ok & (k_valid[b, k] | (ki == qi))
                return ok

            B, Q = self.q_idx.shape
            K = k_idx_t.shape[1]
            self._masks[key] = create_block_mask(mask_mod, B, None, Q, K, device=self.q_idx.device)
        return self._masks[key]


_flex_compiled = None


def _attend(q, k, v, meta: AttnMeta, window: int | None) -> torch.Tensor:
    """GQA attention with document / causal / window masking. Shapes: q `(B,Hq,T,D)`, k/v `(B,Hkv,S,D)`.

    S が `meta` のキーの数より少ないときは、末尾の S 個の位置の K/V として扱う（窓で切ったキャッシュ）。
    """
    S = k.shape[2]
    k_len = None if S == meta.k_idx.shape[1] else S
    if meta.backend == "flex":
        global _flex_compiled
        if _flex_compiled is None:
            from torch.nn.attention.flex_attention import flex_attention

            _flex_compiled = torch.compile(flex_attention, dynamic=False)
        return _flex_compiled(q, k, v, block_mask=meta.flex_mask(window, k_len), enable_gqa=True)
    return F.scaled_dot_product_attention(q, k, v, attn_mask=meta.sdpa_mask(window, k_len), enable_gqa=True)


class PrimulaAttention(nn.Module):
    """GQA attention with QK-Norm, partial RoPE and a per-head sigmoid output gate.

    K/V の射影（`project_kv`）と、渡された K/V を読む attention（`forward`）を分けてある。Pollination では
    ループ r-1 が `project_kv` で作った K/V をループ r の `forward` に渡す。head の出力ゲートは
    `sigmoid(g_j n + b_{tau,j})` で、b だけ型ごとに持つ。

    Args:
        config (PrimulaConfig): Model configuration.
        num_types (int): Number of type-specific gate biases.
    """

    def __init__(self, config: PrimulaConfig, num_types: int = 1):
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        d = config.hidden_size
        self.q_proj = nn.Linear(d, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(d, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(d, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, d, bias=False)
        self.o_proj._is_residual_proj = True
        self.q_norm = PrimulaRMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = PrimulaRMSNorm(self.head_dim, config.rms_norm_eps)
        self.gate_proj = nn.Linear(d, self.num_heads, bias=False)
        self.gate_bias = nn.Parameter(torch.zeros(num_types, self.num_heads))

    def project_kv(self, n: torch.Tensor, rope) -> tuple[torch.Tensor, torch.Tensor]:
        """Project normalised states into (rotated) K and V of shape `(B, Hkv, T, D)`."""
        B, T, _ = n.shape
        n = _lin_in(n, self.k_proj)
        k = self.k_proj(n).view(B, T, self.num_kv_heads, self.head_dim)
        v = self.v_proj(n).view(B, T, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k, out_dtype=v.dtype).transpose(1, 2)
        k = _apply_rope(k, *rope)
        return k, v.transpose(1, 2)

    def forward(self, n, kv, rope, meta: AttnMeta, window: int | None, tau: int = 0) -> torch.Tensor:
        B, T, _ = n.shape
        n = _lin_in(n, self.q_proj)
        q = self.q_proj(n).view(B, T, self.num_heads, self.head_dim)
        k, v = kv
        q = self.q_norm(q, out_dtype=v.dtype).transpose(1, 2)
        q = _apply_rope(q, *rope)
        o = _attend(q, k.to(v.dtype), v, meta, window)  # (B, Hq, T, D)
        gate = torch.sigmoid(_hp(self.gate_proj(n)) + _hp(self.gate_bias[tau]))  # (B, T, Hq)
        o = o.transpose(1, 2) * gate[..., None].to(o.dtype)
        return self.o_proj(o.reshape(B, T, -1))


class PrimulaMLP(nn.Module):
    """SwiGLU with activation limits (gate: upper side, up: both sides), computed in fp32 before the clamp.

    SwiGLU の上限（DeepSeek-V4.1 の `Expert` と同じかけ方）。clamp の前に gate と up を fp32 にする（設計書 §2.1）。

    Args:
        config (PrimulaConfig): Model configuration.
    """

    def __init__(self, config: PrimulaConfig):
        super().__init__()
        d, m = config.hidden_size, config.intermediate_size
        self.limit = config.swiglu_limit
        self.gate_proj = nn.Linear(d, m, bias=False)
        self.up_proj = nn.Linear(d, m, bias=False)
        self.down_proj = nn.Linear(m, d, bias=False)
        self.down_proj._is_residual_proj = True

    def forward(self, n: torch.Tensor) -> torch.Tensor:
        n = _lin_in(n, self.gate_proj)
        g = self.gate_proj(n)
        u = self.up_proj(n)
        dt = g.dtype
        g = _hp(g).clamp(max=self.limit)
        u = _hp(u).clamp(-self.limit, self.limit)
        return self.down_proj((F.silu(g) * u).to(dt))


class PrimulaPlainLayer(nn.Module):
    """Ordinary pre-norm Transformer layer used by Rosette and Corolla (full causal attention, own K/V).

    Rosette・Corolla の通常の層（自分の K/V を読む全文脈の causal attention）。

    Args:
        config (PrimulaConfig): Model configuration.
    """

    def __init__(self, config: PrimulaConfig):
        super().__init__()
        self.attn_norm = PrimulaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.attn = PrimulaAttention(config)
        self.mlp_norm = PrimulaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.mlp = PrimulaMLP(config)

    def forward(self, h, rope, meta, cache_slot=None):
        n = self.attn_norm(h)
        kv = self.attn.project_kv(n, rope)
        if cache_slot is not None:
            kv = cache_slot.extend(kv)
        h = h + _hp(self.attn(n, kv, rope, meta, None))
        h = h + _hp(self.mlp(self.mlp_norm(h)))
        return h


class PrimulaScapeLayer(nn.Module):
    """One weight-shared Core layer, run once per loop with its loop type (pin / thrum).

    Scape の 1 層。ループごとに型 tau（pin / thrum）で呼ばれる。pre-norm は GatedNorm。

    Args:
        config (PrimulaConfig): Model configuration.
    """

    def __init__(self, config: PrimulaConfig):
        super().__init__()
        nt = 2 if config.type_params else 1
        self.attn_norm = PrimulaGatedNorm(config.hidden_size, config.gated_norm_rank, config.rms_norm_eps, nt)
        self.attn = PrimulaAttention(config, nt)
        self.mlp_norm = PrimulaGatedNorm(config.hidden_size, config.gated_norm_rank, config.rms_norm_eps, nt)
        self.mlp = PrimulaMLP(config)

    def kv_of(self, x: torch.Tensor, tau: int, rope) -> tuple[torch.Tensor, torch.Tensor]:
        """K/V projected from the type-`tau` GatedNorm of `x` (used for the Rosette pollen)."""
        return self.attn.project_kv(self.attn_norm(x, tau), rope)

    def forward(self, h, tau, kv_in, rope, meta, window, need_kv_out: bool, own_kv: bool, cache_slot=None):
        """Run the layer.

        Args:
            h (torch.Tensor): `(B, T, d)` fp32 residual stream.
            tau (int): Type index for the type-specific parameters (0 when `type_params` is off).
            kv_in (tuple | None): K/V to read (Pollination). Ignored when `own_kv`.
            rope (tuple): `(cos, sin)` for the current positions.
            meta (AttnMeta): Masking metadata.
            window (int | None): Attention window of this loop type.
            need_kv_out (bool): Project and return this loop's K/V (for the next loop or for own reading).
            own_kv (bool): Read own K/V instead of `kv_in` (non-Pollination arms).
            cache_slot (_KVSlot | None): Decode cache of the K/V this loop reads.

        Returns:
            tuple: `(h, kv_out)`; `kv_out` is None when not requested.
        """
        n = self.attn_norm(h, tau)
        kv_out = self.attn.project_kv(n, rope) if (need_kv_out or own_kv) else None
        kv = kv_out if own_kv else kv_in
        if cache_slot is not None:
            kv = cache_slot.extend(kv)
        h = h + _hp(self.attn(n, kv, rope, meta, window, tau))
        h = h + _hp(self.mlp(self.mlp_norm(h, tau)))
        return h, kv_out


class PrimulaInjection(nn.Module):
    """Contractive input injection `h <- A_bar * h + B_bar * e` (Parcae, diagonal A and B).

    入力注入。A = -exp(log_A)、Δ = softplus(δ)、Ā = exp(Δ A)（0〜1）、B̄ = Δ B。初期は Ā≈0.5・B̄≈0.69。

    Args:
        config (PrimulaConfig): Model configuration.
    """

    def __init__(self, config: PrimulaConfig):
        super().__init__()
        d = config.hidden_size
        self.log_A = nn.Parameter(torch.zeros(d))
        self.delta = nn.Parameter(torch.full((d,), float(config.injection_delta_init)))
        self.B = nn.Parameter(torch.ones(d))

    def coefficients(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(A_bar, B_bar)` in fp32."""
        dt = F.softplus(_hp(self.delta))
        a_bar = torch.exp(-dt * torch.exp(_hp(self.log_A)))
        return a_bar, dt * _hp(self.B)

    def forward(self, h: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        a_bar, b_bar = self.coefficients()
        return a_bar * h + b_bar * e


class PrimulaReadout(nn.Module):
    """Readout from the Scape states into Corolla.

    読み出し。"last" は c = W·rms(s_R)、"mean" は c = W_m·m、"corolla" は c = W_m·m + W_d·d
    （m=(p+t)/2・d=(p-t)/2、p / t は最後の pin / thrum の rms 正規化）。W_m=I・W_d=0 で初期化するので、
    学習開始時の "corolla" と "mean" は同じ出力になる（設計書 §2.3 ③）。

    Args:
        config (PrimulaConfig): Model configuration.
    """

    def __init__(self, config: PrimulaConfig):
        super().__init__()
        d = config.hidden_size
        self.mode = config.readout
        self.eps = config.rms_norm_eps
        self.w_m = nn.Linear(d, d, bias=False)
        self.w_m._eye_init = True
        if self.mode == "corolla":
            self.w_d = nn.Linear(d, d, bias=False)
            self.w_d._zero_init = True

    def forward(self, last: torch.Tensor, last_pin: torch.Tensor, last_thrum: torch.Tensor, zero_diff: bool = False):
        if self.mode == "last":
            return _hp(self.w_m(_lin_in(_rms(last, self.eps), self.w_m)))
        p, t = _rms(last_pin, self.eps), _rms(last_thrum, self.eps)
        c = _hp(self.w_m(_lin_in((p + t) / 2, self.w_m)))
        if self.mode == "corolla" and not zero_diff:
            c = c + _hp(self.w_d(_lin_in((p - t) / 2, self.w_d)))
        return c


# ---------------------------------------------------------------------------
# Decode cache
# ---------------------------------------------------------------------------


class _KVSlot:
    """Append-only K/V store of one (consumer loop, layer).

    1 つの（読む側のループ・層）の K/V。`keep` があれば、次の呼び出しで読まれうる末尾 `keep` 個だけを残す
    （thrum の窓 w では w-1 個。設計書 §2.6 の容量の削減）。

    Args:
        keep (int | None): Number of most recent positions to keep after each call (None = all).
    """

    def __init__(self, keep: int | None = None):
        self.k = None
        self.v = None
        self.keep = keep

    def extend(self, kv):
        """Append this call's K/V and return all K/V the current queries may read."""
        k, v = kv
        if self.k is not None:
            k = torch.cat([self.k, k], dim=2)
            v = torch.cat([self.v, v], dim=2)
        if self.keep is not None and k.shape[2] > self.keep:
            # copy: a view of the tail would keep the whole prefill buffer alive
            n = self.keep
            self.k, self.v = k[:, :, k.shape[2] - n :].clone(), v[:, :, v.shape[2] - n :].clone()
        else:
            self.k, self.v = k, v
        return k, v


class PrimulaCache:
    """Decode cache ("normal" mode of design §2.6).

    通常方式の KV キャッシュ。「読む側のループ r・層 l」ごとに、ループ r が読む K/V（Pollination では
    ループ r-1 が作ったもの、r=1 は Rosette の花粉）を、過去の位置について保持する。最後のループが作る K/V は
    誰も読まないので持たない。R は生成の途中で変えられない。

    thrum のループ（窓 w）が読む K/V は、次の位置から読まれうる末尾の w-1 個だけを残す。
    TODO(§2.6): 終端共有方式は未実装（評価用の実装は eval_kv_share.py）。

    Args:
        config (PrimulaConfig): Model configuration.
        num_loops (int): Loop count R used throughout the generation.
    """

    def __init__(self, config: PrimulaConfig, num_loops: int):
        self.num_loops = num_loops
        self.rosette = [_KVSlot() for _ in range(config.rosette_layers)]
        self.corolla = [_KVSlot() for _ in range(config.corolla_layers)]
        self.scape = []
        for r in range(1, num_loops + 1):
            w = config.thrum_window if r % 2 == 0 else None  # loop r is thrum when r is even
            keep = None if w is None else max(w - 1, 0)
            self.scape.append([_KVSlot(keep) for _ in range(config.scape_layers)])
        self.k_doc = None
        self.k_valid = None
        self.length = 0
        self.last_doc = None
        self.last_pos = None
        self.seen_valid = None  # (B,) whether the row has had a non-padding token

    def get_seq_length(self) -> int:
        return self.length


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------


@dataclass
class PrimulaModelOutput(ModelOutput):
    """Output of `PrimulaModel`.

    Args:
        last_hidden_state: `(B, T, d)` final normalised hidden states.
        past_key_values: `PrimulaCache` when `use_cache`.
        loop_states: Per-loop final Scape states `[(B, T, d)] * R` when `output_loop_states`.
        loop_kvs: Per-loop projected K/V lists when `output_loop_states` (diagnostics of design §6.2); None for the
            last loop (it passes no K/V on) and without pollination.
    """

    last_hidden_state: torch.Tensor | None = None
    past_key_values: PrimulaCache | None = None
    loop_states: list | None = None
    loop_kvs: list | None = None


@dataclass
class PrimulaCausalLMOutput(ModelOutput):
    """Output of `PrimulaForCausalLM`.

    Args:
        loss: Mean (or sum, with `loss_reduction="sum"`) next-token loss.
        num_loss_tokens: Number of tokens that entered the loss.
        logits: `(B, T, vocab)` logits (None when the fused loss path is used).
        past_key_values: `PrimulaCache` when `use_cache`.
        loop_states: See `PrimulaModelOutput`.
        loop_kvs: See `PrimulaModelOutput`.
    """

    loss: torch.Tensor | None = None
    num_loss_tokens: torch.Tensor | None = None
    logits: torch.Tensor | None = None
    past_key_values: PrimulaCache | None = None
    loop_states: list | None = None
    loop_kvs: list | None = None


class PrimulaPreTrainedModel(PreTrainedModel):
    config: PrimulaConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["PrimulaPlainLayer", "PrimulaScapeLayer"]
    _supports_sdpa = True

    @torch.no_grad()
    def _init_weights(self, module):
        std = self.config.initializer_range
        if isinstance(module, nn.Linear):
            if getattr(module, "_zero_init", False):
                nn.init.zeros_(module.weight)
            elif getattr(module, "_eye_init", False):
                nn.init.eye_(module.weight)
            elif getattr(module, "_is_residual_proj", False) and self.config.residual_init_scale:
                nn.init.normal_(module.weight, 0.0, std / math.sqrt(2 * self.config.num_hidden_layers))
            else:
                nn.init.normal_(module.weight, 0.0, std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, 0.0, std)
        elif isinstance(module, PrimulaRMSNorm):
            nn.init.zeros_(module.weight)
        elif isinstance(module, PrimulaGatedNorm):
            nn.init.constant_(module.gate_bias, float(self.config.gated_norm_bias_init))
        elif isinstance(module, PrimulaAttention):
            nn.init.zeros_(module.gate_bias)
        elif isinstance(module, PrimulaInjection):
            nn.init.zeros_(module.log_A)
            nn.init.constant_(module.delta, float(self.config.injection_delta_init))
            nn.init.ones_(module.B)

    @torch.no_grad()
    def init_weights_by_name(self, seed: int) -> None:
        """Re-initialise every module from an RNG seeded by `(seed, module name)`.

        モジュール名と seed から決めた乱数で、各モジュールを初期化し直す。構成の違うモデル
        （例: `readout="corolla"` だけが持つ `w_d`）でも、名前が同じモジュールは同じ初期値になるので、
        代理実験の構成間で共通パラメータの初期値がそろう。共有（tie）された重みは最初の 1 回だけ初期化する。

        Args:
            seed (int): Base seed.

        Returns:
            None
        """
        seen: set[int] = set()
        for name, module in self.named_modules():
            own = [id(q) for q in module.parameters(recurse=False)]
            if own and all(i in seen for i in own):
                continue
            seen.update(own)
            mixed = torch.tensor([(seed ^ zlib.crc32(name.encode())) & 0xFFFFFFFF], dtype=torch.int64)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(int(_hash32(mixed).item()))
                self._init_weights(module)


class PrimulaModel(PrimulaPreTrainedModel):
    """Primula backbone: Rosette -> Scape x R (pin / thrum) -> Readout -> Corolla.

    Primula の本体。`forward` の主な引数:

    * `num_loops`: この呼び出しの R（省略時は `config.num_loops`）。マイクロバッチ内の全系列で共通
    * `loop_seed`: 系列ごとの h_0 のシード（int か `(B,)`）。省略時は `config.inference_seed`
    * `full_backprop`: True なら全ループに逆伝播（warmup）。False なら最後の `tbptt_loops` ループだけ
    * `position_ids`: packing 時の文書内の位置。0 の位置から新しい文書が始まるとみなす

    Args:
        config (PrimulaConfig): Model configuration.
    """

    def __init__(self, config: PrimulaConfig):
        super().__init__(config)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.rosette = nn.ModuleList([PrimulaPlainLayer(config) for _ in range(config.rosette_layers)])
        self.looped = config.scape_layers > 0
        if self.looped:
            self.prelude_norm = PrimulaRMSNorm(config.hidden_size, config.rms_norm_eps)
            self.injection = PrimulaInjection(config)
            self.scape = nn.ModuleList([PrimulaScapeLayer(config) for _ in range(config.scape_layers)])
            self.readout = PrimulaReadout(config)
        self.corolla = nn.ModuleList([PrimulaPlainLayer(config) for _ in range(config.corolla_layers)])
        self.norm = PrimulaRMSNorm(config.hidden_size, config.rms_norm_eps)
        self.rotary = PrimulaRotary(config)
        self.gradient_checkpointing = False
        self.post_init()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def compile_blocks(self) -> None:
        """`torch.compile` the MLP and pre-norms of every layer (fuses the fp32 element-wise ops).

        MLP と pre-norm だけを compile する。2B・4K の smoke では、活性化のメモリが約 3 割減り、速度が約 3 割上がった
        （attention は FlexAttention 側で compile 済み）。
        """
        for name in ("rosette", "scape", "corolla"):
            for layer in getattr(self, name, []):
                layer.mlp.compile()
                layer.attn_norm.compile()
                layer.mlp_norm.compile()

    # -- helpers -----------------------------------------------------------

    def _type_index(self, tau: int) -> int:
        return tau if self.config.type_params else 0

    def _window(self, tau: int) -> int | None:
        return self.config.thrum_window if tau == THRUM else None

    def _ckpt(self, fn, *args):
        if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
            from torch.utils.checkpoint import checkpoint

            return checkpoint(fn, *args, use_reentrant=False)
        return fn(*args)

    def _positions(self, input_ids, position_ids, cache: PrimulaCache | None, attention_mask=None):
        """Return `(position_ids, doc_index, q_idx)` for the current tokens.

        `attention_mask`（`(B, past + T)` または `(B, T)`、0 が padding）があり `position_ids` がなければ、
        位置は padding を数えない通し番号にする（左詰めの padding はすべて位置 0）。
        """
        B, T = input_ids.shape
        dev = input_ids.device
        past = cache.length if cache is not None else 0
        q_idx = torch.arange(past, past + T, device=dev)[None].expand(B, T)
        valid = attention_mask[:, -T:].bool() if attention_mask is not None else torch.ones(B, T, dtype=torch.bool, device=dev)
        # a row that has not had a real token yet (left padding so far) starts from "before position / doc 0"
        seen = (
            cache.seen_valid
            if cache is not None and cache.seen_valid is not None
            else torch.zeros(B, dtype=torch.bool, device=dev)
        )
        if position_ids is None and attention_mask is not None:
            m = attention_mask.long()
            if m.shape[1] == T and past and cache is not None and cache.last_pos is not None:
                base = torch.where(seen, cache.last_pos, torch.full_like(cache.last_pos, -1))
                position_ids = (base[:, None] + torch.cumsum(m, dim=1)).clamp(min=0)  # (B, T) mask while decoding
            else:
                position_ids = (torch.cumsum(m, dim=1) - 1).clamp(min=0)[:, -T:]
        if position_ids is None:
            if cache is not None and cache.last_pos is not None:
                base = torch.where(seen, cache.last_pos, torch.full_like(cache.last_pos, -1))
                position_ids = base[:, None] + 1 + torch.arange(T, device=dev)[None]
            else:
                position_ids = q_idx.clone()
        # a document starts at position 0 and at the first real token of a row (a window may begin mid-document);
        # padding never opens a document
        first = valid & (torch.cumsum(valid.long(), dim=1) == 1) & ~seen[:, None]
        start = ((position_ids == 0) & valid) | first
        if cache is not None and cache.last_doc is not None:
            base = torch.where(seen, cache.last_doc, torch.full_like(cache.last_doc, -1))
        else:
            base = torch.full((B,), -1, dtype=torch.long, device=dev)
        doc = (base[:, None] + torch.cumsum(start.long(), dim=1)).clamp(min=0)
        return position_ids, doc, q_idx

    # -- forward -----------------------------------------------------------

    def forward(
        self,
        input_ids: torch.LongTensor,
        position_ids: torch.LongTensor | None = None,
        num_loops: int | None = None,
        loop_seed: int | torch.Tensor | None = None,
        full_backprop: bool = False,
        past_key_values: PrimulaCache | None = None,
        use_cache: bool = False,
        output_loop_states: bool = False,
        zero_corolla_diff: bool = False,
        attention_mask: torch.Tensor | None = None,
        **kwargs,
    ) -> PrimulaModelOutput:
        cfg = self.config
        B, T = input_ids.shape
        dev = input_ids.device
        R = int(num_loops if num_loops is not None else cfg.num_loops)
        if self.looped and R < 2:
            raise ValueError("num_loops must be >= 2")

        cache = past_key_values
        if use_cache and cache is None:
            cache = PrimulaCache(cfg, R)
        if cache is not None and self.looped and cache.num_loops != R:
            raise ValueError(f"cache was built for R={cache.num_loops}, got R={R}")

        if attention_mask is not None:
            past = cache.length if cache is not None else 0
            if attention_mask.shape != (B, past + T) and attention_mask.shape != (B, T):
                raise ValueError(f"attention_mask must be (B, past+T) or (B, T), got {tuple(attention_mask.shape)}")
            if past and attention_mask.shape[1] == past + T:
                known = cache.k_valid if cache.k_valid is not None else torch.ones(B, past, dtype=torch.bool, device=dev)
                if not torch.equal(attention_mask[:, :past].bool(), known):
                    raise ValueError("the past part of attention_mask differs from the cached one; prefill again")
        position_ids, doc, q_idx = self._positions(input_ids, position_ids, cache, attention_mask)
        k_doc = doc if cache is None or cache.k_doc is None else torch.cat([cache.k_doc, doc], dim=1)
        k_idx = torch.arange(k_doc.shape[1], device=dev)[None].expand(B, -1)
        k_valid = None
        if attention_mask is not None or (cache is not None and cache.k_valid is not None):
            cur = attention_mask[:, -T:].bool() if attention_mask is not None else torch.ones(B, T, dtype=torch.bool, device=dev)
            if cache is not None and cache.length:
                prev = cache.k_valid
                if prev is None:
                    prev = torch.ones(B, cache.length, dtype=torch.bool, device=dev)
                k_valid = torch.cat([prev, cur], dim=1)
            else:
                k_valid = cur
        # Decoding calls have a new key count every time: Flex would rebuild the block mask and recompile, so
        # calls that extend a cache use SDPA (Codex M4). Training and the first (prefill) call keep the configured
        # backend.
        backend = "sdpa" if cache is not None and cache.length else cfg.attn_backend
        meta = AttnMeta(q_idx, k_idx, doc, k_doc, backend=backend, k_valid=k_valid)
        rope = self.rotary(position_ids)

        h = _hp(self.embed_tokens(input_ids))
        for i, layer in enumerate(self.rosette):
            slot = cache.rosette[i] if cache is not None else None
            h = self._ckpt(lambda x, layer=layer, slot=slot: _tagged("rosette", layer, x, rope, meta, slot), h)

        loop_states, loop_kvs = ([], []) if output_loop_states else (None, None)
        if self.looped:
            e = self.prelude_norm(h)
            if loop_seed is None:
                loop_seed = cfg.inference_seed
            seed = torch.as_tensor(loop_seed, dtype=torch.int64, device=dev).reshape(-1).expand(B)
            s = initial_state_noise(seed, doc, position_ids, cfg.hidden_size).to(e.dtype)
            first_grad = 1 if full_backprop else max(1, R - cfg.tbptt_loops + 1)
            kv_prev = None
            last_pin = last_thrum = None
            for r in range(1, R + 1):
                tau = PIN if r % 2 == 1 else THRUM
                ti = self._type_index(tau)
                window = self._window(tau)
                track = torch.is_grad_enabled() and r >= first_grad
                where = f"loop{r}/{'pin' if tau == PIN else 'thrum'}"
                with torch.set_grad_enabled(track):
                    if r == 1 and cfg.pollination:
                        pollen_tau = self._type_index(THRUM)
                        kv_prev = [_tagged(where, layer.kv_of, e, pollen_tau, rope) for layer in self.scape]
                    s = self.injection(s, e)
                    need_out = cfg.pollination and (r < R)
                    kv_out = []
                    for l, layer in enumerate(self.scape):
                        slot = cache.scape[r - 1][l] if cache is not None else None
                        kv_in = kv_prev[l] if cfg.pollination else None

                        def run(x, kvi_k, kvi_v, layer=layer, ti=ti, window=window, slot=slot, need_out=need_out,
                                where=where):
                            kvi = None if kvi_k is None else (kvi_k, kvi_v)
                            out, kvo = _tagged(
                                where, layer, x, ti, kvi, rope, meta, window, need_out, not cfg.pollination, slot
                            )
                            return (out,) if kvo is None else (out, kvo[0], kvo[1])

                        res = self._ckpt(run, s, *(kv_in if kv_in is not None else (None, None)))
                        s = res[0]
                        kv_out.append((res[1], res[2]) if len(res) == 3 else None)
                    if output_loop_states:
                        loop_states.append(s)
                        loop_kvs.append(kv_out if need_out else None)  # the last loop passes no K/V on
                    if tau == PIN:
                        last_pin = s
                    else:
                        last_thrum = s
                    kv_prev = kv_out
            h = self.readout(s, last_pin, last_thrum, zero_diff=zero_corolla_diff)

        for i, layer in enumerate(self.corolla):
            slot = cache.corolla[i] if cache is not None else None
            h = self._ckpt(lambda x, layer=layer, slot=slot: _tagged("corolla", layer, x, rope, meta, slot), h)
        h = self.norm(h)
        if not torch.is_autocast_enabled(dev.type):
            h = h.to(self.embed_tokens.weight.dtype)

        if cache is not None:
            cache.k_doc = k_doc
            cache.k_valid = k_valid
            cache.length += T
            # position / document of the last real token of each row (kept when this chunk is all padding)
            cur = attention_mask[:, -T:].bool() if attention_mask is not None else torch.ones(B, T, dtype=torch.bool, device=dev)
            has = cur.any(dim=1)
            last = (cur.long() * torch.arange(1, T + 1, device=dev)).argmax(dim=1)
            lp = position_ids.gather(1, last[:, None])[:, 0]
            ld = doc.gather(1, last[:, None])[:, 0]
            if cache.last_pos is not None:
                lp = torch.where(has, lp, cache.last_pos)
                ld = torch.where(has, ld, cache.last_doc)
            cache.last_pos, cache.last_doc = lp, ld
            cache.seen_valid = has if cache.seen_valid is None else cache.seen_valid | has
        return PrimulaModelOutput(
            last_hidden_state=h,
            past_key_values=cache if use_cache else None,
            loop_states=loop_states,
            loop_kvs=loop_kvs,
        )


# ---------------------------------------------------------------------------
# Fused linear cross-entropy (design §5.3)
# ---------------------------------------------------------------------------


class _FusedLinearCrossEntropy(torch.autograd.Function):
    """Sum of token cross-entropies of `hidden @ weight.T` without materialising all logits.

    出力ヘッドと cross-entropy を融合し、全 logits を保存しない（設計書 §5.3）。前向きの中でチャンクごとに
    隠れ状態の勾配と出力重みの勾配を求めて保持し、逆向きでは上流の勾配（スカラー）を掛けるだけにする。
    """

    @staticmethod
    def forward(ctx, hidden, weight, labels, chunk_size, compute_dtype):
        n = hidden.shape[0]
        w = weight.to(compute_dtype)
        need_h, need_w = ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        grad_h = torch.empty_like(hidden) if need_h else None
        grad_w = torch.zeros(weight.shape, dtype=_hp_dtype(weight.dtype), device=weight.device) if need_w else None
        total = torch.zeros((), dtype=_hp_dtype(hidden.dtype), device=hidden.device)
        for i in range(0, n, chunk_size):
            h = hidden[i : i + chunk_size].to(compute_dtype)
            y = labels[i : i + chunk_size]
            logits = _hp(h @ w.t())
            lse = torch.logsumexp(logits, dim=-1)
            total += (lse - logits.gather(1, y[:, None]).squeeze(1)).sum()
            if need_h or need_w:
                p = torch.exp(logits - lse[:, None])
                p[torch.arange(p.shape[0], device=p.device), y] -= 1.0
                p = p.to(compute_dtype)
                if need_h:
                    grad_h[i : i + chunk_size] = (p @ w).to(hidden.dtype)
                if need_w:
                    grad_w += _hp(p.t() @ h)
        ctx.save_for_backward(*(t for t in (grad_h, grad_w) if t is not None))
        ctx.has = (need_h, need_w)
        ctx.w_dtype = weight.dtype
        return total

    @staticmethod
    def backward(ctx, grad_out):
        saved = list(ctx.saved_tensors)
        need_h, need_w = ctx.has
        gh = gw = None
        if need_h:
            g = saved.pop(0)
            gh = (_hp(g) * _hp(grad_out)).to(g.dtype)
        if need_w:
            gw = (saved.pop(0) * _hp(grad_out)).to(ctx.w_dtype)
        return gh, gw, None, None, None


def fused_linear_cross_entropy(
    hidden: torch.Tensor, weight: torch.Tensor, labels: torch.Tensor, chunk_size: int = 1024
) -> torch.Tensor:
    """Sum of cross-entropies of `hidden @ weight.T` against `labels` (all labels must be valid).

    出力ヘッドを融合した cross-entropy の和。autocast が有効ならその dtype で行列積を行う。

    Args:
        hidden (torch.Tensor): `(N, d)` hidden states.
        weight (torch.Tensor): `(V, d)` output embedding.
        labels (torch.Tensor): `(N,)` target ids (no ignore index).
        chunk_size (int): Rows per chunk.

    Returns:
        torch.Tensor: Scalar fp32 sum of losses.
    """
    dev = hidden.device.type
    dt = torch.get_autocast_dtype(dev) if torch.is_autocast_enabled(dev) else hidden.dtype
    with torch.autocast(dev, enabled=False):
        return _FusedLinearCrossEntropy.apply(hidden, weight, labels, chunk_size, dt)


class PrimulaForCausalLM(PrimulaPreTrainedModel):
    """Primula with a tied LM head.

    次トークン予測。packing 時は `position_ids` が 0 の位置（文書の先頭）を予測するラベルを loss から除く。
    `loss_reduction="sum"` では和と対象トークン数を返し、DDP での global token mean は呼び出し側が
    係数 W/N を掛けて作る（設計書 §2.1「loss の正規化」）。

    Args:
        config (PrimulaConfig): Model configuration.
    """

    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: PrimulaConfig):
        super().__init__(config)
        self.model = PrimulaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self):
        return self.model.embed_tokens

    def set_input_embeddings(self, value):
        self.model.embed_tokens = value

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.LongTensor,
        labels: torch.LongTensor | None = None,
        position_ids: torch.LongTensor | None = None,
        num_loops: int | None = None,
        loop_seed: int | torch.Tensor | None = None,
        full_backprop: bool = False,
        past_key_values: PrimulaCache | None = None,
        use_cache: bool = False,
        output_loop_states: bool = False,
        zero_corolla_diff: bool = False,
        attention_mask: torch.Tensor | None = None,
        loss_reduction: str = "mean",
        fused_loss: bool = True,
        return_logits: bool | None = None,
        **kwargs,
    ) -> PrimulaCausalLMOutput:
        """Run the model and (optionally) the next-token loss.

        Args:
            input_ids (torch.LongTensor): `(B, T)` token ids.
            labels (torch.LongTensor | None): `(B, T)` targets aligned with `input_ids` (shifted inside); -100 ignored.
            position_ids (torch.LongTensor | None): `(B, T)` positions inside each packed document.
            num_loops (int | None): Loop count R.
            loop_seed (int | torch.Tensor | None): Seed(s) of the initial state.
            full_backprop (bool): Backpropagate through all loops (warmup) instead of TBPTT.
            past_key_values (PrimulaCache | None): Decode cache.
            use_cache (bool): Return / update a `PrimulaCache`.
            output_loop_states (bool): Return per-loop states and K/V (diagnostics).
            zero_corolla_diff (bool): Evaluate with the Corolla difference term set to 0 (design §6.2).
            attention_mask (torch.Tensor | None): `(B, past + T)` or `(B, T)`; 0 marks padding.
            loss_reduction (str): "mean" or "sum".
            fused_loss (bool): Use the fused linear cross-entropy (no full logits).
            return_logits (bool | None): Compute full logits. Defaults to `labels is None or not fused_loss`.

        Returns:
            PrimulaCausalLMOutput: Loss, token count, logits, cache and diagnostics.

        Raises:
            ValueError: If `loss_reduction` is unknown.
        """
        if loss_reduction not in ("mean", "sum"):
            raise ValueError("loss_reduction must be 'mean' or 'sum'")
        out = self.model(
            input_ids,
            position_ids=position_ids,
            num_loops=num_loops,
            loop_seed=loop_seed,
            full_backprop=full_backprop,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_loop_states=output_loop_states,
            zero_corolla_diff=zero_corolla_diff,
            attention_mask=attention_mask,
        )
        hidden = out.last_hidden_state
        if return_logits is None:
            return_logits = labels is None or not fused_loss
        logits = self.lm_head(hidden) if return_logits else None

        loss = n_tok = None
        if labels is not None:
            tgt = labels[:, 1:].clone()
            if position_ids is not None:
                tgt[position_ids[:, 1:] == 0] = -100  # never predict the first token of the next document
            if attention_mask is not None:
                am = attention_mask[:, -tgt.shape[1] - 1 :].bool()
                tgt[~(am[:, 1:] & am[:, :-1])] = -100  # no padding targets and no prediction from padding
            valid = tgt != -100
            n_tok = valid.sum()
            if fused_loss:
                loss = fused_linear_cross_entropy(hidden[:, :-1][valid], self.lm_head.weight, tgt[valid])
            else:
                lg = logits if logits is not None else self.lm_head(hidden)
                loss = F.cross_entropy(_hp(lg[:, :-1][valid]), tgt[valid], reduction="sum")
            if loss_reduction == "mean":
                loss = loss / n_tok.clamp(min=1)
        return PrimulaCausalLMOutput(
            loss=loss,
            num_loss_tokens=n_tok,
            logits=logits,
            past_key_values=out.past_key_values,
            loop_states=out.loop_states,
            loop_kvs=out.loop_kvs,
        )


# ---------------------------------------------------------------------------
# FP8 linear layers (design §5.2)
# ---------------------------------------------------------------------------

FP8_RECIPES = ("tensor", "mx")
_FP8_TARGETS = {"attn": ("q_proj", "k_proj", "v_proj", "o_proj"), "mlp": ("gate_proj", "up_proj", "down_proj")}
# Where the current forward is (set by PrimulaModel.forward): "rosette" / "corolla" or (loop r, type tau).
_FP8_CTX = {"where": "rosette"}
# Quantisation statistics, filled only while FP8_MONITOR["on"] is True (one dict per quantised tensor).
# Recording is skipped while torch.compile traces (run the monitored forward eagerly, e.g. with
# torch.compiler.set_stance("force_eager")), so the tag and the switch never become guards of a compiled graph.
FP8_MONITOR = {"on": False, "rows": []}


def _tagged(where: str, fn, *args):
    """Call `fn(*args)` with the FP8 monitor tag set to `where`.

    checkpointing の再計算でも同じタグになるよう、タグは checkpoint される関数の中で設定する。
    """
    if not torch.compiler.is_compiling():
        _FP8_CTX["where"] = where
    return fn(*args)


def _fp8_max(fmt: torch.dtype) -> float:
    return float(torch.finfo(fmt).max)


def _fp8_emax(fmt: torch.dtype) -> int:
    # exponent of the largest normal: e4m3fn 448 = 1.75 * 2^8, e5m2 57344 = 1.75 * 2^15
    return 8 if fmt == torch.float8_e4m3fn else 15


def _quant_tensor(x: torch.Tensor, fmt: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """Tensor-wise dynamic scaling: the absolute maximum maps to the largest finite value of `fmt`.

    Returns `(q, inv_scale)` with `x ≈ q.float() * inv_scale` (inv_scale is a 0-d fp32 tensor).
    """
    xf = x.float()
    amax = xf.abs().amax().clamp_min(1e-12)
    scale = _fp8_max(fmt) / amax
    q = (xf * scale).clamp(-_fp8_max(fmt), _fp8_max(fmt)).to(fmt)
    return q, (1.0 / scale).to(torch.float32)


def _quant_mx(x: torch.Tensor, fmt: torch.dtype, block: int = 32) -> tuple[torch.Tensor, torch.Tensor]:
    """MX scaling (OCP MX v1.0): one power-of-two scale per `block` elements along the last dim.

    共有指数は floor(log2(amax)) - emax（要素形式の最大の指数）。ブロックの最大値は [2^emax, 2^(emax+1)) に入るので、
    形式の最大値（E4M3 は 448）を超えた分は飽和させる。

    Returns `(q, scales)` with `q` of shape `x.shape` and `scales` `(rows, cols // block)` as float32 powers of two.
    """
    R, K = x.shape
    xb = x.float().view(R, K // block, block)
    amax = xb.abs().amax(-1)
    e = torch.floor(torch.log2(amax.clamp_min(2.0**-126))) - _fp8_emax(fmt)
    # -126, not e8m0's -127: 2^-127 is subnormal in fp32 and compiled (Triton) kernels flush it to zero, so an all-zero
    # block (e.g. the gradient of a position without a label) became 0 / 0 = NaN
    e = e.clamp(-126, 127)
    scale = torch.exp2(e)
    q = (xb / scale[..., None]).clamp(-_fp8_max(fmt), _fp8_max(fmt)).to(fmt).view(R, K)
    return q, scale


def _to_blocked(s: torch.Tensor) -> torch.Tensor:
    """Swizzle a `(rows, cols)` scale matrix into the cuBLAS block-scaling layout (SWIZZLE_32_4_4)."""
    rows, cols = s.shape
    rb, cb = -(-rows // 128), -(-cols // 4)
    pad = torch.zeros((rb * 128, cb * 4), device=s.device, dtype=s.dtype)
    pad[:rows, :cols] = s
    blocks = pad.view(rb, 128, cb, 4).permute(0, 2, 1, 3)
    return blocks.reshape(-1, 4, 32, 4).transpose(1, 2).reshape(-1, 32, 16).flatten()


def _record(kind: str, x: torch.Tensor, q: torch.Tensor, fmt: torch.dtype, name: str, where) -> None:
    if torch.compiler.is_compiling() or not FP8_MONITOR["on"]:
        return
    with torch.no_grad():
        nz = x != 0
        n = max(int(nz.sum()), 1)
        under = int((nz & (q.float() == 0)).sum()) / n
        sat = int((q.float().abs() >= _fp8_max(fmt)).sum()) / x.numel()
    FP8_MONITOR["rows"].append({"name": name, "where": where, "kind": kind, "underflow": under, "saturated": sat})


def _fp8_gemm(a: torch.Tensor, bt: torch.Tensor, fa: torch.dtype, fb: torch.dtype, recipe: str,
              out_dtype: torch.dtype, tag: tuple) -> torch.Tensor:
    """`a @ bt.T` with both operands quantised to FP8 along the contraction dim (fp32 accumulation).

    a: `(M, K)`, bt: `(N, K)`. On CPU (tests) the quantised values are dequantised and multiplied in fp32,
    which is what the kernel computes up to the accumulation order.
    """
    name, where, ka, kb = tag
    if recipe == "tensor":
        qa, sa = _quant_tensor(a, fa)
        qb, sb = _quant_tensor(bt, fb)
        _record(ka, a, qa, fa, name, where)
        _record(kb, bt, qb, fb, name, where)
        if a.is_cuda:
            return torch._scaled_mm(qa, qb.t(), scale_a=sa, scale_b=sb, out_dtype=out_dtype)
        return ((qa.float() * sa) @ (qb.float() * sb).t()).to(out_dtype)
    qa, sa = _quant_mx(a, fa)
    qb, sb = _quant_mx(bt, fb)
    _record(ka, a, qa, fa, name, where)
    _record(kb, bt, qb, fb, name, where)
    if a.is_cuda:
        st, sw = F.ScalingType.BlockWise1x32, F.SwizzleType.SWIZZLE_32_4_4
        return F.scaled_mm(
            qa, qb.t(), _to_blocked(sa.to(torch.float8_e8m0fnu)), st, _to_blocked(sb.to(torch.float8_e8m0fnu)), st,
            sw, sw, output_dtype=out_dtype,
        )
    deq_a = (qa.float().view(*sa.shape, 32) * sa[..., None]).view_as(qa)
    deq_b = (qb.float().view(*sb.shape, 32) * sb[..., None]).view_as(qb)
    return (deq_a @ deq_b.t()).to(out_dtype)


class _FP8Linear(torch.autograd.Function):
    """`x @ W.T` with E4M3 activations / weights and E5M2 output gradients (design §5.2).

    mx では出力勾配も E4M3 にする。cuBLAS の MXFP8（BlockWise1x32）は E4M3 同士の積しか受け付けず（torch 2.14.1 で
    確認）、32 要素ごとのスケールで勾配の範囲を賄う。

    スケールは呼び出しごとにその場で求め、履歴を持たない。逆向きでは保存した入力（量子化前）から量子化し直すので、
    activation checkpointing の再計算でも同じ量子化になる。
    """

    @staticmethod
    def forward(ctx, x, weight, recipe, name):
        where = None if torch.compiler.is_compiling() else _FP8_CTX["where"]
        ctx.save_for_backward(x, weight)
        ctx.recipe, ctx.name, ctx.where = recipe, name, where
        return _fp8_gemm(x, weight, torch.float8_e4m3fn, torch.float8_e4m3fn, recipe, torch.bfloat16,
                         (name, where, "x", "w"))

    @staticmethod
    def backward(ctx, gy):
        x, weight = ctx.saved_tensors
        tag = (ctx.name, ctx.where)
        fg = torch.float8_e5m2 if ctx.recipe == "tensor" else torch.float8_e4m3fn
        gx = gw = None
        if ctx.needs_input_grad[0]:
            gx = _fp8_gemm(gy, weight.t().contiguous(), fg, torch.float8_e4m3fn, ctx.recipe,
                           torch.bfloat16, (*tag, "dy", "wt")).to(x.dtype)
        if ctx.needs_input_grad[1]:
            gw = _fp8_gemm(gy.t().contiguous(), x.t().contiguous(), fg, torch.float8_e4m3fn,
                           ctx.recipe, torch.float32, (*tag, "dyt", "xt")).to(weight.dtype)
        return gx, gw, None, None


class PrimulaFP8Linear(nn.Linear):
    """`nn.Linear` whose matmul runs in FP8 while `fp8_recipe` is set (parameters and state dict unchanged).

    `convert_to_fp8` がクラスを差し替える。重みの原本は fp32 のまま。次元が量子化の単位（tensor: 16、mx: 32）で
    割り切れない呼び出しと、`fp8_recipe` が None のときは通常の nn.Linear として計算する。
    """

    fp8_recipe: str | None = None
    fp8_name: str = ""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        unit = 32 if self.fp8_recipe == "mx" else 16
        if (
            self.fp8_recipe is None
            or self.bias is not None
            or x.shape[-1] % unit
            or self.out_features % unit
            or x.numel() // x.shape[-1] % unit
        ):
            return super().forward(x)
        shape = x.shape
        if torch.is_autocast_enabled(x.device.type):
            # like autocast for nn.Linear: the saved input is bf16 (RMSNorm returns fp32; saving that doubles memory)
            x = x.to(torch.get_autocast_dtype(x.device.type))
        with torch.autocast(x.device.type, enabled=False):
            # the name is for the monitor only (eager); reading it while compiling would guard on it and recompile
            # every layer (each has its own name) until dynamo's recompile limit drops the rest to eager
            name = "" if torch.compiler.is_compiling() else self.fp8_name
            y = _FP8Linear.apply(x.reshape(-1, shape[-1]), self.weight, self.fp8_recipe, name)
        return y.view(*shape[:-1], self.out_features)


def convert_to_fp8(model: nn.Module, recipe: str | None) -> list[str]:
    """Run the q/k/v/o and gate/up/down projections of Rosette / Scape / Corolla in FP8 (`recipe=None` turns it off).

    埋め込み・出力ヘッド・正規化・attention の計算・出力ゲート（attn.gate_proj）・入力注入・Corolla Readout・
    型ごとのパラメータは元の精度のまま（設計書 §5.2）。

    Args:
        model (nn.Module): A PrimulaModel or PrimulaForCausalLM.
        recipe (str | None): "tensor", "mx" or None.

    Returns:
        list[str]: Names of the converted linear layers.

    Raises:
        ValueError: If `recipe` is unknown.
    """
    if recipe is not None and recipe not in FP8_RECIPES:
        raise ValueError(f"recipe must be one of {FP8_RECIPES} or None, got {recipe!r}")
    names = []
    for mname, mod in model.named_modules():
        kind = "attn" if isinstance(mod, PrimulaAttention) else "mlp" if isinstance(mod, PrimulaMLP) else None
        if kind is None:
            continue
        for attr in _FP8_TARGETS[kind]:
            lin = getattr(mod, attr)
            if type(lin) is nn.Linear:
                lin.__class__ = PrimulaFP8Linear
            lin.fp8_recipe = recipe
            lin.fp8_name = f"{mname}.{attr}"
            names.append(lin.fp8_name)
    return names


__all__ = [
    "PrimulaCache",
    "PrimulaFP8Linear",
    "convert_to_fp8",
    "PrimulaForCausalLM",
    "PrimulaModel",
    "PrimulaPreTrainedModel",
    "fused_linear_cross_entropy",
    "initial_state_noise",
    "make_loop_seed",
    "sample_num_loops",
]
