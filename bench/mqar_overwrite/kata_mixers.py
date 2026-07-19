"""Self-contained KATA sequence mixers for the Zoology harness.

Drop this file into a Zoology clone as ``zoology/mixers/kata_matched.py``. It wraps the
production KATA kernels shipped in this repo (the ``kata`` package on LinAtt), so the
benchmark reproduces from LinAtt + an unmodified official Zoology (see setup.sh).

Requires the LinAtt ``kata`` package importable, i.e. PYTHONPATH must include
``<repo>/repositories/flash-linear-attention/LinAtt``. All three mixers take Zoology's
``(d_model, num_heads, ...)`` signature and add ``state_size(...)`` for LanguageModel.

Mixers (all at head_dim = d_model/num_heads):
  KataQuadraticMixer  -- O(T^2) SPD flash attention.  score_kind concat|sum ; use_decay -> gated.
  DeltaKataMixer      -- O(T) full-SPD delta-rule via the flash kernel (content erase, no decay).
  KataDeltaMixer      -- O(T) SPD-feature delta-rule via fla chunk_gated_delta_rule; use_decay -> gated.
"""
from __future__ import annotations
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

# Production KATA quadratic kernels (the `kata` package must be importable from LinAtt).
from kata.parallel_kata_attn import (
    parallel_kata_attn,
    parallel_kata_attn_sum,
    parallel_kata_attn_decay,
)
from fla.modules.l2norm import l2norm
from fla.ops.gated_delta_rule import chunk_gated_delta_rule


@torch.compile
def _spd_delta_core(qg, kg, v, beta, scale):
    """Materialized SPD delta-rule (WY parallel form), pure torch, NO feat cap / no kernel.
    qg,kg: (B,T,H,M,E)  v: (B,T,H,V)  beta: (B,T,H). Concat-SPD kernel S[t,s]=sum_m (q_m.k_m)^2,
    feature-norm normalized so <psi(k),psi(k)>=1 (complete erase). Pure delta-rule (no decay):
      u_t = beta_t (v_t - sum_{s<t} Skk[t,s] u_s);  o_t = sum_{s<=t} Sqk[t,s] u_s.
    O(T^2) memory + one triangular solve; practical to ~4096. Used for the delta-KATA row so
    the benchmark does not depend on a head-dim-64-tuned Triton delta kernel."""
    Skk = (torch.einsum('bthme,bshme->bhtsm', kg, kg) ** 2).sum(-1)   # (B,H,T,T)
    Sqk = (torch.einsum('bthme,bshme->bhtsm', qg, kg) ** 2).sum(-1)
    nk = (((kg * kg).sum(-1)) ** 2).sum(-1).clamp_min(1e-12).sqrt().permute(0, 2, 1)  # (B,H,T)
    nq = (((qg * qg).sum(-1)) ** 2).sum(-1).clamp_min(1e-12).sqrt().permute(0, 2, 1)
    Skk = Skk * scale / (nk.unsqueeze(-1) * nk.unsqueeze(-2))
    Sqk = Sqk * scale / (nq.unsqueeze(-1) * nk.unsqueeze(-2))
    b = beta.permute(0, 2, 1).unsqueeze(-1)                            # (B,H,T,1)
    L = b * torch.tril(Skk, -1)
    bv = b * v.permute(0, 2, 1, 3)
    U = torch.linalg.solve_triangular(L, bv, upper=False, unitriangular=True)
    O = torch.tril(Sqk) @ U
    return O.permute(0, 2, 1, 3).contiguous()                        # (B,T,H,V)


@torch.compile
def _spd_delta_core_gated(qg, kg, v, beta, c, scale):
    """GDN-style gated SPD delta-rule (pure torch). Same WY form as _spd_delta_core but the
    contribution of s to t decays by exp(c_t - c_s) (c = cumsum of per-(token,head) log-decay),
    so the erase/read are recency-weighted. c: (B,T,H)."""
    Skk = (torch.einsum('bthme,bshme->bhtsm', kg, kg) ** 2).sum(-1)
    Sqk = (torch.einsum('bthme,bshme->bhtsm', qg, kg) ** 2).sum(-1)
    nk = (((kg * kg).sum(-1)) ** 2).sum(-1).clamp_min(1e-12).sqrt().permute(0, 2, 1)
    nq = (((qg * qg).sum(-1)) ** 2).sum(-1).clamp_min(1e-12).sqrt().permute(0, 2, 1)
    Skk = Skk * scale / (nk.unsqueeze(-1) * nk.unsqueeze(-2))
    Sqk = Sqk * scale / (nq.unsqueeze(-1) * nk.unsqueeze(-2))
    cH = c.permute(0, 2, 1)                                            # (B,H,T)
    D = torch.exp((cH.unsqueeze(-1) - cH.unsqueeze(-2)).clamp(max=0.0))  # (B,H,T,T) exp(c_t-c_s)
    Skk = Skk * D; Sqk = Sqk * D
    b = beta.permute(0, 2, 1).unsqueeze(-1)
    L = b * torch.tril(Skk, -1)
    bv = b * v.permute(0, 2, 1, 3)
    U = torch.linalg.solve_triangular(L, bv, upper=False, unitriangular=True)
    O = torch.tril(Sqk) @ U
    return O.permute(0, 2, 1, 3).contiguous()


class KataQuadraticMixer(nn.Module):
    """FlashAttention-style quadratic KATA-SPD. score_kind: 'concat' -> sum_g(q_g.k_g)^2,
    'sum' -> sum_{g,h}(q_g.k_h)^2. use_decay adds a GDN-style data-dependent recency gate
    (concat only) -> the 'gated' KATA variant."""

    def __init__(self, d_model, num_heads=2, num_groups=2, score_kind="concat",
                 use_short_conv=True, conv_size=4, use_output_norm=True, expand_v=1,
                 qk_norm=True, norm_q="l2", norm_k="l2", use_decay=False,
                 use_rope=False, rope_theta=10000.0, layer_idx=None, **kwargs):
        super().__init__()
        assert score_kind in ("concat", "sum")
        assert d_model % num_heads == 0
        self.h, self.dh = num_heads, d_model // num_heads
        assert self.dh % num_groups == 0, (self.dh, num_groups)
        self.num_groups = num_groups
        self.expand_v = int(expand_v)
        self.dv, self.value_dim = self.dh * self.expand_v, d_model * self.expand_v
        self.use_short_conv, self.use_output_norm = use_short_conv, use_output_norm
        self.qk_norm, self.norm_q, self.norm_k = qk_norm, norm_q, norm_k
        self.use_decay, self.use_rope, self.layer_idx = use_decay, use_rope, layer_idx
        if use_rope:
            from fla.modules import RotaryEmbedding
            self.rotary = RotaryEmbedding(dim=self.dh, base=rope_theta, interleaved=True)
        self._score_kind_is_sum = (score_kind == "sum")
        self._scale = 1.0 / math.sqrt(self.dh // num_groups)
        self._attn = parallel_kata_attn_sum if score_kind == "sum" else parallel_kata_attn
        if use_decay:
            assert score_kind == "concat", "decay kernel is concat-only"
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, self.value_dim, bias=False)
        self.wo = nn.Linear(self.value_dim, d_model, bias=False)
        if use_short_conv:
            self.q_conv1d = nn.Conv1d(d_model, d_model, conv_size, padding=conv_size - 1, groups=d_model, bias=False)
            self.k_conv1d = nn.Conv1d(d_model, d_model, conv_size, padding=conv_size - 1, groups=d_model, bias=False)
            self.v_conv1d = nn.Conv1d(self.value_dim, self.value_dim, conv_size, padding=conv_size - 1, groups=self.value_dim, bias=False)
        if qk_norm and norm_q == "rmsnorm":
            self.q_norm = nn.RMSNorm(self.dh, eps=1e-5)
        if qk_norm and norm_k == "rmsnorm":
            self.k_norm = nn.RMSNorm(self.dh, eps=1e-5)
        if use_output_norm:
            self.o_norm = nn.RMSNorm(self.dv, eps=1e-5)
        if use_decay:
            self.dt_proj = nn.Linear(d_model, num_heads, bias=False)
            A = torch.empty(num_heads).uniform_(0, 16)
            self.A_log = nn.Parameter(torch.log(A))
            dt = torch.exp(torch.rand(num_heads) * (math.log(0.1) - math.log(0.001))
                           + math.log(0.001)).clamp_min(1e-4)
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

    def _conv(self, proj, conv, x):
        y = proj(x).transpose(1, 2)
        y = conv(y)[:, :, :x.shape[1]]
        return y.transpose(1, 2).contiguous()

    def forward(self, x):
        B, T, _ = x.shape
        if self.use_short_conv:
            q, k, v = self._conv(self.wq, self.q_conv1d, x), self._conv(self.wk, self.k_conv1d, x), self._conv(self.wv, self.v_conv1d, x)
        else:
            q, k, v = self.wq(x), self.wk(x), self.wv(x)
        q = q.view(B, T, self.h, self.dh); k = k.view(B, T, self.h, self.dh); v = v.view(B, T, self.h, self.dv)
        if self.qk_norm:
            q = l2norm(q) if self.norm_q == "l2" else self.q_norm(q)
            k = l2norm(k) if self.norm_k == "l2" else self.k_norm(k)
        if self.use_rope:  # RoPE on q,k before the SPD score (absolute rotation -> OOD-length sensitive)
            q, k = self.rotary(q, k)
        _dt = q.dtype
        if self.use_decay:
            dt = F.softplus(self.dt_proj(x) + self.dt_bias)
            c = (-self.A_log.float().exp() * dt.float()).cumsum(dim=1).contiguous()
            o = parallel_kata_attn_decay(q.bfloat16(), k.bfloat16(), v.bfloat16(), c.float(),
                                         num_groups=self.num_groups, scale=self._scale).to(_dt)
        else:
            o = self._attn(q.bfloat16(), k.bfloat16(), v.bfloat16(),
                           num_groups=self.num_groups, scale=self._scale).to(_dt)
        if self.use_output_norm:
            o = self.o_norm(o)
        return self.wo(o.reshape(B, T, self.value_dim))

    def state_size(self, sequence_length: int = 2048, **_):
        # KATA-SSM recurrent state S in R^{feat x d_v} per head, stored bf16 (2 B/elem).
        # concat: block-diagonal SPD feature = M * E(E+1)/2 groups; sum: the full
        # symmetric feature (M*E)(M*E+1)/2 = d_head(d_head+1)/2.
        E = self.dh // self.num_groups
        if self._score_kind_is_sum:
            feat = self.dh * (self.dh + 1) // 2
        else:
            feat = self.num_groups * (E * (E + 1) // 2)
        return 2 * self.h * feat * self.dv


class DeltaKataMixer(nn.Module):
    """Full-SPD delta-rule (content erase (k_s.k_t)^2, no temporal decay; beta=sigmoid(b_proj)).
    Pure-torch materialized WY form (`_spd_delta_core`) -- self-contained, robust at any head_dim
    (the Triton flash-delta kernel is tuned only for head_dim=64). l2-norm on q,k + scale=1 gives
    the complete self-erase. num_groups=1 = full second-degree SPD feature."""

    def __init__(self, d_model, num_heads=2, num_groups=1, expand_v=1, use_short_conv=True,
                 conv_size=4, use_output_norm=True, qk_l2norm=True, use_decay=False,
                 layer_idx=None, **kwargs):
        super().__init__()
        assert d_model % num_heads == 0
        self.h, self.dh = num_heads, d_model // num_heads
        self.M, self.E = num_groups, self.dh // num_groups
        assert self.dh % num_groups == 0
        self.expand_v = expand_v
        self.dv, self.value_dim = self.dh * expand_v, d_model * expand_v
        self.use_short_conv, self.use_output_norm, self.qk_l2norm = use_short_conv, use_output_norm, qk_l2norm
        self.use_decay, self.layer_idx = use_decay, layer_idx
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, self.value_dim, bias=False)
        self.b_proj = nn.Linear(d_model, num_heads, bias=False)
        self.wo = nn.Linear(self.value_dim, d_model, bias=False)
        if use_short_conv:
            self.q_conv1d = nn.Conv1d(d_model, d_model, conv_size, padding=conv_size - 1, groups=d_model, bias=False)
            self.k_conv1d = nn.Conv1d(d_model, d_model, conv_size, padding=conv_size - 1, groups=d_model, bias=False)
            self.v_conv1d = nn.Conv1d(self.value_dim, self.value_dim, conv_size, padding=conv_size - 1, groups=self.value_dim, bias=False)
        if use_output_norm:
            self.o_norm = nn.RMSNorm(self.dv, eps=1e-5)
        if use_decay:  # GDN-style data-dependent recency gate
            self.dt_proj = nn.Linear(d_model, num_heads, bias=False)
            self.A_log = nn.Parameter(torch.log(torch.empty(num_heads).uniform_(0, 16)))
            dt = torch.exp(torch.rand(num_heads) * (math.log(0.1) - math.log(0.001))
                           + math.log(0.001)).clamp_min(1e-4)
            self.dt_bias = nn.Parameter(dt + torch.log(-torch.expm1(-dt)))

    def _conv(self, proj, conv, x):
        y = proj(x).transpose(1, 2)
        y = conv(y)[:, :, :x.shape[1]]
        return y.transpose(1, 2).contiguous()

    def forward(self, x):
        B, T, _ = x.shape
        if self.use_short_conv:
            q, k, v = self._conv(self.wq, self.q_conv1d, x), self._conv(self.wk, self.k_conv1d, x), self._conv(self.wv, self.v_conv1d, x)
        else:
            q, k, v = self.wq(x), self.wk(x), self.wv(x)
        q = q.view(B, T, self.h, self.dh); k = k.view(B, T, self.h, self.dh)
        if self.qk_l2norm:
            q, k = l2norm(q), l2norm(k)
        q = q.float(); k = k.float(); v = v.view(B, T, self.h, self.dv).float()
        beta = torch.sigmoid(self.b_proj(x)).float()
        qg = q.view(B, T, self.h, self.M, self.E); kg = k.view(B, T, self.h, self.M, self.E)
        if self.use_decay:
            g = -self.A_log.float().exp() * F.softplus(self.dt_proj(x).float() + self.dt_bias)  # (B,T,h)
            c = g.cumsum(dim=1)
            o = _spd_delta_core_gated(qg, kg, v, beta, c, 1.0).to(x.dtype)
        else:
            o = _spd_delta_core(qg, kg, v, beta, 1.0).to(x.dtype)
        if self.use_output_norm:
            o = self.o_norm(o)
        return self.wo(o.reshape(B, T, self.value_dim))

    def state_size(self, sequence_length: int = 2048, **_):
        # SSM-equivalent state: the delta-rule carries S in R^{feat x d_v} per head, where the
        # SPD feature is the full symmetric packing feat = M * E(E+1)/2 (M=1 -> d_head(d_head+1)/2).
        # bf16 (2 B/elem). NOT the O(T^2)/2dL cost of the materialized reference implementation.
        E = self.dh // self.M
        feat = self.M * (E * (E + 1) // 2)
        return 2 * self.h * feat * self.dv


class KataDeltaMixer(nn.Module):
    """SPD-feature delta-rule via fla chunk_gated_delta_rule on the packed psi(q),psi(k).
    feat = M*E(E+1)/2 must be <=256 (fla K cap). use_decay -> GDN-style gate = gated-delta KATA."""

    def __init__(self, d_model, num_heads=2, num_groups=16, expand_v=1, use_short_conv=True,
                 conv_size=4, use_output_norm=True, use_decay=False, layer_idx=None, **kwargs):
        super().__init__()
        assert d_model % num_heads == 0
        self.h, self.dh = num_heads, d_model // num_heads
        self.M, self.E = num_groups, self.dh // num_groups
        assert self.dh % num_groups == 0
        self.feat = self.M * self.E * (self.E + 1) // 2
        assert self.feat <= 256, f"psi feat={self.feat}>256 exceeds fla cap; raise num_groups"
        self.expand_v = expand_v
        self.dv, self.value_dim = self.dh * expand_v, d_model * expand_v
        self.use_short_conv, self.use_output_norm, self.use_decay = use_short_conv, use_output_norm, use_decay
        self._w = math.sqrt(2.0)
        self.wq = nn.Linear(d_model, d_model, bias=False)
        self.wk = nn.Linear(d_model, d_model, bias=False)
        self.wv = nn.Linear(d_model, self.value_dim, bias=False)
        self.b_proj = nn.Linear(d_model, num_heads, bias=False)
        self.wo = nn.Linear(self.value_dim, d_model, bias=False)
        if use_short_conv:
            self.q_conv1d = nn.Conv1d(d_model, d_model, conv_size, padding=conv_size - 1, groups=d_model, bias=False)
            self.k_conv1d = nn.Conv1d(d_model, d_model, conv_size, padding=conv_size - 1, groups=d_model, bias=False)
            self.v_conv1d = nn.Conv1d(self.value_dim, self.value_dim, conv_size, padding=conv_size - 1, groups=self.value_dim, bias=False)
        if use_decay:
            self.a_proj = nn.Linear(d_model, num_heads, bias=False)
            A = torch.empty(num_heads).uniform_(0, 16)
            self.A_log = nn.Parameter(torch.log(A))
            self.dt_bias = nn.Parameter(torch.full((num_heads,), -6.0))
        if use_output_norm:
            self.o_norm = nn.RMSNorm(self.dv, eps=1e-5)

    def _psi(self, x):
        B, T, H, _ = x.shape
        xg = x.view(B, T, H, self.M, self.E)
        outer = xg.unsqueeze(-1) * xg.unsqueeze(-2)
        w = torch.full((self.E, self.E), self._w, device=x.device, dtype=x.dtype)
        w.diagonal().fill_(1.0)
        iu = torch.triu_indices(self.E, self.E, 0, device=x.device)
        return (outer * w)[..., iu[0], iu[1]].reshape(B, T, H, self.feat)

    def _conv(self, proj, conv, x):
        y = proj(x).transpose(1, 2)
        y = conv(y)[:, :, :x.shape[1]]
        return y.transpose(1, 2).contiguous()

    def forward(self, x):
        B, T, _ = x.shape
        if self.use_short_conv:
            q, k, v = self._conv(self.wq, self.q_conv1d, x), self._conv(self.wk, self.k_conv1d, x), self._conv(self.wv, self.v_conv1d, x)
        else:
            q, k, v = self.wq(x), self.wk(x), self.wv(x)
        q = q.view(B, T, self.h, self.dh); k = k.view(B, T, self.h, self.dh); v = v.view(B, T, self.h, self.dv)
        q, k = l2norm(q), l2norm(k)
        pq, pk = self._psi(q), self._psi(k)
        beta = torch.sigmoid(self.b_proj(x))
        if self.use_decay:
            g = -self.A_log.float().exp() * F.softplus(self.a_proj(x).float() + self.dt_bias)
        else:
            g = torch.zeros(B, T, self.h, device=x.device)
        _dt = v.dtype
        o = chunk_gated_delta_rule(pq.to(_dt), pk.to(_dt), v, g=g.float(), beta=beta.to(_dt),
                                   use_qk_l2norm_in_kernel=False)[0].to(_dt)
        if self.use_output_norm:
            o = self.o_norm(o)
        return self.wo(o.reshape(B, T, self.value_dim))

    def state_size(self, sequence_length: int = 2048, **_):
        # SSM state S in R^{feat x d_v} per head (feat = M*E(E+1)/2), bf16 (2 B/elem).
        return 2 * self.h * self.feat * self.dv


class MHARoPE(nn.Module):
    """Multi-head softmax attention WITH rotary position embeddings (fair positional baseline).

    Zoology's stock ``MHA`` has no positional encoding, which makes repeated-key overwrite
    unsolvable (softmax cannot tell which of two writes to the same key is later). RoPE restores
    temporal order. ``rope_theta`` is the rotary base; small theta -> longest wavelength ~= the
    sequence length (fine positional resolution), large theta -> standard LLM default.
    """
    def __init__(self, d_model: int, num_heads: int = 1, bias: bool = True, dropout: float = 0.0,
                 rope_theta: float = 10000.0, layer_idx: int = None, **kwargs):
        super().__init__()
        from einops import rearrange
        from fla.modules import RotaryEmbedding
        self._rearrange = rearrange
        self.d_model = d_model; self.num_heads = num_heads; self.layer_idx = layer_idx
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.head_dim = d_model // num_heads
        self.dropout_p = dropout
        self.Wqkv = nn.Linear(d_model, 3 * d_model, bias=bias)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope_theta = rope_theta
        self.rotary = RotaryEmbedding(dim=self.head_dim, base=rope_theta, interleaved=True)

    def forward(self, x: torch.Tensor):
        rearrange = self._rearrange
        qkv = self.Wqkv(x)
        qkv = rearrange(qkv, "... (three h d) -> ... three h d", three=3, d=self.head_dim)
        q, k, v = qkv.unbind(dim=2)             # each [B, S, H, D]
        q, k = self.rotary(q, k)                # apply RoPE to q,k
        seqlen = x.shape[1]
        scale = 1.0 / math.sqrt(q.shape[-1])
        scores = torch.einsum("bthd,bshd->bhts", q, k * scale)
        causal = torch.triu(torch.full((seqlen, seqlen), -10000.0, device=scores.device), 1)
        scores = scores + causal.to(scores.dtype)
        attn = torch.softmax(scores, dim=-1, dtype=v.dtype)
        attn = F.dropout(attn, self.dropout_p if self.training else 0.0)
        out = torch.einsum("bhts,bshd->bthd", attn, v)
        return self.out_proj(rearrange(out, "... h d -> ... (h d)"))

    def state_size(self, batch_size: int = 1, sequence_length: int = 2048, **_):
        return 2 * self.d_model * sequence_length
