"""Parallel (quadratic) KATA-SPD attention in Triton — FlashAttention-style.

Forks the structure of `fla.ops.attn.parallel.parallel_attn_fwd_kernel` but
replaces the softmax score path with the SPD-concat identity

    A[t, s] = Sum_{i=1..M} <q_i[t], k_i[s]> ** 2
            = <psi_concat(q_t), psi_concat(k_s)>

where psi_concat splits the d-dim head into M groups of E = d/M and
concatenates vec(g_i g_i^T). No psi is ever materialized in HBM — the M
per-group dot products are computed inside SRAM from the same Q, K we'd
load for vanilla attention.

Compared to softmax-FA:
- no online max tracking (kata scores are nonneg; no overflow stabilization)
- denominator is just Sum_s A[t, s] (no exp, no log-sum-exp)
- otherwise the tile-fused recipe is identical: load Q tile, iterate K/V
  blocks, accumulate normalized output

Forward-only for now; backward to follow once forward throughput is
verified on H100.
"""

import math

import torch
import triton

# Triton kernels (fwd/bwd, decay-aware, concat + sum) live in kata/kernels/.
from kata.kernels.parallel_kata import (
    parallel_kata_attn_bwd_kernel_dkdv_M1,
    parallel_kata_attn_bwd_kernel_dkdv_M2,
    parallel_kata_attn_bwd_kernel_dkdv_M4,
    parallel_kata_attn_bwd_kernel_dq_M1,
    parallel_kata_attn_bwd_kernel_dq_M2,
    parallel_kata_attn_bwd_kernel_dq_M4,
    parallel_kata_attn_bwd_preprocess,
    parallel_kata_attn_fwd_kernel,
    parallel_kata_attn_sum_fwd_kernel,
)
from kata.kernels.parallel_kata_sum import (
    parallel_kata_attn_sum_bwd_kernel_dkdv_M2,
    parallel_kata_attn_sum_bwd_kernel_dkdv_M4,
    parallel_kata_attn_sum_bwd_kernel_dq_M2,
    parallel_kata_attn_sum_bwd_kernel_dq_M4,
)


def _kata_use_tma():
    """TMA (Hopper sm_90+) accelerates the streamed value/key loads in the fwd
    and dq kernels; on older archs it emulates (slower), so gate it to Hopper."""
    try:
        return torch.cuda.get_device_capability()[0] >= 9
    except Exception:
        return False


_USE_TMA = _kata_use_tma()


def _kata_ensure_allocator():
    """Re-assert KATA's TMA scratch allocator right before launching a TMA kernel.
    triton's allocator is a single global that other libs (e.g. tilelang/GDN) can
    clobber at runtime, and the clobber survives into torch's autograd backward —
    so set it defensively at each fwd/bwd launch site, not just at import."""
    if _USE_TMA:
        def _alloc(size, alignment, stream):
            return torch.empty(size, dtype=torch.int8, device="cuda")
        triton.set_allocator(_alloc)


def parallel_kata_attn_bwd(
    q,
    k,
    v,
    o,
    den,
    do,
    num_groups,
    scale,
    bQ=64,
    bK=64,
):
    """Backward for kata-quadratic attention.

    Currently a pure-pytorch reference (recomputes A in fp32, materializes the
    (T,T) score matrix). Correct but O(T²) memory in the score tensor — fine
    for T<=2048 at moderate B but not the eventual production path. A fused
    two-pass Triton bwd is planned (see fused_kernel_plan.md §4 Tier C).
    """
    B, T, HQ, d_k = q.shape
    H = k.shape[2]
    d_v = v.shape[-1]
    M = num_groups
    E = d_k // M

    # Promote to fp32 for the bwd math.
    qf = q.float()
    kf = k.float()
    vf = v.float()
    dof = do.float()
    Df = den.float().clamp_min(1e-12)

    # Expand K, V to HQ via GQA replication (assume G = HQ // H).
    G = HQ // H
    if G > 1:
        kf = (
            kf.unsqueeze(3)
            .expand(B, T, H, G, d_k)
            .reshape(B, T, HQ, d_k)
            .contiguous()
        )
        vf = (
            vf.unsqueeze(3)
            .expand(B, T, H, G, d_v)
            .reshape(B, T, HQ, d_v)
            .contiguous()
        )

    # Per-group dot products: qk[b, h, t, s, m] = scale * sum_e q[b,t,h,m*E+e] k[b,s,h,m*E+e]
    qg = qf.view(B, T, HQ, M, E)
    kg = kf.view(B, T, HQ, M, E)
    qk = torch.einsum("bthme,bshme->bhtsm", qg, kg) * scale  # (B, HQ, T, T, M)
    A = (qk * qk).sum(-1)  # (B, HQ, T, T)

    # Causal mask
    causal = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.bool))
    A = A * causal.unsqueeze(0).unsqueeze(0)
    P = A / Df.permute(0, 2, 1).unsqueeze(-1)  # (B, HQ, T, T)

    # delta[b, h, t] = <o[t], do[t]>
    of = o.float()
    delta = (of * dof).sum(-1)  # (B, T, HQ)
    delta = delta.permute(0, 2, 1)  # (B, HQ, T)

    # dV[b, s, h, d] = Σ_t P[t,s] dO[t, d]
    do_p = dof.permute(0, 2, 1, 3)  # (B, HQ, T, d_v)
    dV = torch.einsum("bhts,bhtv->bhsv", P, do_p)  # (B, HQ, T, d_v)

    # dA[t,s] = (<dO[t], V[s]> - delta[t]) / D[t]
    v_p = vf.permute(0, 2, 1, 3)  # (B, HQ, T, d_v)
    dN_V = torch.einsum("bhtv,bhsv->bhts", do_p, v_p)
    Df_bht = Df.permute(0, 2, 1)  # (B, HQ, T)
    dA = (dN_V - delta.unsqueeze(-1)) / Df_bht.unsqueeze(-1)
    dA = dA * causal.unsqueeze(0).unsqueeze(0)

    # da[b, h, t, s, m] = 2 * qk * dA
    da = 2.0 * qk * dA.unsqueeze(-1)  # (B, HQ, T, T, M)

    # dq_i[t, e] = scale * Σ_s da[t,s,i] * k_i[s, e]
    dQ = scale * torch.einsum("bhtsm,bshme->bthme", da, kg)  # (B, T, HQ, M, E)
    dQ = dQ.reshape(B, T, HQ, d_k).contiguous()

    # dk_i[s, e] = scale * Σ_t da[t,s,i] * q_i[t, e]
    dK_full = scale * torch.einsum(
        "bhtsm,bthme->bshme", da, qg
    )  # (B, T, HQ, M, E)
    dK_full = dK_full.reshape(B, T, HQ, d_k)

    if G > 1:
        # Sum dk, dv across query-head groups that share the same kv head.
        dK = dK_full.view(B, T, H, G, d_k).sum(3).contiguous()
        dV_p = dV.permute(0, 2, 1, 3)  # (B, T, HQ, d_v)
        dV = dV_p.view(B, T, H, G, d_v).sum(3).contiguous()
    else:
        dK = dK_full.contiguous()
        dV = dV.permute(0, 2, 1, 3).contiguous()

    return dQ.to(q.dtype), dK.to(k.dtype), dV.to(v.dtype)


class ParallelKataAttnFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, num_groups, scale, bQ, bK, use_triton_bwd, cu_seqlens):
        if scale is None:
            scale = 1.0 / math.sqrt(q.shape[-1] // num_groups)
        o, den = parallel_kata_attn_fwd_impl(
            q, k, v, num_groups, scale, bQ, bK, cu_seqlens=cu_seqlens
        )
        ctx.save_for_backward(q, k, v, o, den)
        ctx.num_groups = num_groups
        ctx.scale = scale
        ctx.bQ = bQ
        ctx.bK = bK
        ctx.use_triton_bwd = use_triton_bwd
        ctx.cu_seqlens = cu_seqlens
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, den = ctx.saved_tensors
        H = k.shape[2]
        HQ = q.shape[2]
        varlen = ctx.cu_seqlens is not None
        # Triton bwd supports M in {1, 2, 4}, MHA only (G=1); varlen forces it (M=1).
        if (ctx.use_triton_bwd or varlen) and ctx.num_groups in (1, 2, 4) and H == HQ:
            dq, dk, dv = parallel_kata_attn_bwd_triton(
                q,
                k,
                v,
                o,
                den,
                do.contiguous(),
                ctx.num_groups,
                ctx.scale,
                ctx.bQ,
                ctx.bK,
                cu_seqlens=ctx.cu_seqlens,
            )
        else:
            dq, dk, dv = parallel_kata_attn_bwd(
                q,
                k,
                v,
                o,
                den,
                do.contiguous(),
                ctx.num_groups,
                ctx.scale,
                ctx.bQ,
                ctx.bK,
            )
        return dq, dk, dv, None, None, None, None, None, None


def parallel_kata_attn(
    q, k, v, num_groups=4, scale=None, bQ=64, bK=64, use_triton_bwd=True,
    cu_seqlens=None,
):
    """Autograd-wrapped quadratic kata-attention (fwd + bwd).

    cu_seqlens : optional (n_seq+1,) int token offsets. When given, q,k,v are
        packed variable-length tensors with a leading batch of 1 (vLLM / ragged
        batches); the same kernels run over per-sequence chunks. Forward supports
        M in {1,2,4}; the varlen backward currently supports M=1 (MHA).
    """
    return ParallelKataAttnFunction.apply(
        q, k, v, num_groups, scale, bQ, bK, use_triton_bwd, cu_seqlens
    )


_CHUNK_IDX_CACHE = {}  # (data_ptr, numel, chunk_size) -> (cu_seqlens ref, chunk_indices)


def _prepare_chunk_indices(cu_seqlens, chunk_size):
    """(total_chunks, 2) int32 map: col0 = seq index, col1 = local chunk index.
    Mirrors fla.ops.utils.prepare_chunk_indices without the fla dependency.

    Cached on cu_seqlens identity: the same cu_seqlens is passed to every
    attention layer in a forward pass, so build it once (the .tolist() sync +
    H2D copy is ~0.25ms and otherwise dominates small ragged batches). A strong
    ref to cu_seqlens is held while cached so its data_ptr can't be reused."""
    key = (cu_seqlens.data_ptr(), int(cu_seqlens.numel()), chunk_size)
    hit = _CHUNK_IDX_CACHE.get(key)
    if hit is not None and hit[0] is cu_seqlens:
        return hit[1]
    lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()
    idx = torch.cat([torch.arange(triton.cdiv(int(n), chunk_size)) for n in lens])
    ci = torch.stack([idx.eq(0).cumsum(0) - 1, idx], 1).to(
        device=cu_seqlens.device, dtype=torch.int32
    )
    if len(_CHUNK_IDX_CACHE) > 64:
        _CHUNK_IDX_CACHE.pop(next(iter(_CHUNK_IDX_CACHE)))
    _CHUNK_IDX_CACHE[key] = (cu_seqlens, ci)
    return ci


def parallel_kata_attn_fwd_impl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    num_groups: int,
    scale: float,
    bQ: int,
    bK: int,
    c: torch.Tensor = None,
    cu_seqlens: torch.Tensor = None,
):
    """Quadratic kata-attention forward (causal). Returns (o, den).

    c : optional (B, T, HQ) fp32 cumulative log-decay; if given the score is
        multiplied by exp(c_t - c_s) (GDN-style recency decay).
    cu_seqlens : optional (n_seq+1,) int token offsets for packed variable-length
        input (q,k,v then have a leading batch of 1). When given, uses a FIXED tile
        bQ (autotune bypassed) so the chunk map matches the grid; decay unsupported.

    o   : (B, T, HQ, d_v) same dtype as v
    den : (B, T, HQ) fp32 — Sum_{s<=t} <psi(q_t), psi(k_s)>, saved for bwd
    """
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    _kata_ensure_allocator()
    B, T, HQ, d_k = q.shape
    _, _, H, _ = k.shape
    d_v = v.shape[-1]
    assert k.shape[:2] == (B, T) and v.shape[:2] == (B, T)
    assert HQ % H == 0, "GQA requires HQ multiple of H"
    G = HQ // H
    assert d_k % num_groups == 0, f"d_k={d_k} not divisible by M={num_groups}"
    M = num_groups
    E = d_k // M
    if scale is None:
        # We square the score: keep scale = 1 / sqrt(E) so per-group
        # standardized inner products stay O(1) before squaring.
        scale = 1.0 / math.sqrt(E)

    bV = d_v
    NV = 1
    dev = q.device
    o = torch.empty(B, T, HQ, d_v, device=dev, dtype=v.dtype)
    den = torch.empty(B, T, HQ, device=dev, dtype=torch.float32)
    has_decay = c is not None
    c_arg = c.contiguous() if has_decay else den  # dummy when unused (not read)

    IS_VARLEN = cu_seqlens is not None
    if IS_VARLEN:
        assert B == 1, "varlen expects packed batch dim 1"
        assert not has_decay, "varlen + decay not supported"
        cu = cu_seqlens.to(device=dev, dtype=torch.int32)
        chunk_indices = _prepare_chunk_indices(cu, bQ)
        NT = chunk_indices.shape[0]
        # fixed tile (autotune bypassed): the chunk map is built for this exact bQ.
        parallel_kata_attn_fwd_kernel.fn[(NV, NT, B * HQ)](
            q, k, v, o, den, c_arg, scale, 0,
            H=H, M=M, d_k=d_k, d_v=d_v, HQ=HQ, G=G, bQ=bQ, bV=bV, bK=bQ,
            HAS_DECAY=False, VARLEN=True, USE_TMA=_USE_TMA,
            cu_seqlens=cu, chunk_indices=chunk_indices,
            num_warps=4, num_stages=3,
        )
        return o, den

    # dense: bQ autotuned. Program-id order (idx_v, idx_q, idx_bh) -- i_v fastest
    # (best block->SM scheduling / L2 locality; the swapped order regressed ~1.5x).
    grid = lambda meta: (NV, triton.cdiv(T, meta["bQ"]), B * HQ)
    parallel_kata_attn_fwd_kernel[grid](
        q, k, v, o, den, c_arg, scale, T,
        H=H, M=M, d_k=d_k, d_v=d_v, HQ=HQ, G=G, bV=bV,
        HAS_DECAY=has_decay, USE_TMA=_USE_TMA,
    )
    return o, den


def _kata_decay_ref(q, k, v, c, num_groups, scale):
    """Differentiable PyTorch reference for the decayed normalized SPD attention
    (matches the Triton fwd: score (scale*q.k)^2 per group, * exp(min(c_t-c_s,0)),
    causal, sum-normalized). Materializes T^2 -- used only in the bwd recompute.
    """
    B, T, H, Kd = q.shape
    M = num_groups
    E = Kd // M
    qg = q.view(B, T, H, M, E)
    kg = k.view(B, T, H, M, E)
    qk = torch.einsum("bthme,bshme->bhtsm", qg, kg)
    A = ((scale * qk) ** 2).sum(-1)  # (B,H,T,T)
    cH = c.transpose(1, 2)  # (B,H,T)
    dec = torch.exp(torch.clamp(cH[:, :, :, None] - cH[:, :, None, :], max=0.0))
    tri = torch.tril(torch.ones(T, T, device=q.device, dtype=A.dtype))
    A = A * dec * tri
    o = torch.einsum("bhts,bshd->bthd", A, v) / (
        A.sum(-1).transpose(1, 2)[..., None] + 1e-20
    )
    return o


class _KataDecayFunction(torch.autograd.Function):
    """Triton forward (fast) + autograd-recompute backward (correct, incl. dc).
    The Triton decay backward is a perf TODO; this is correctness-complete."""

    @staticmethod
    def forward(ctx, q, k, v, c, num_groups, scale):
        if scale is None:
            scale = 1.0 / math.sqrt(q.shape[-1] // num_groups)
        o, _ = parallel_kata_attn_fwd_impl(
            q, k, v, num_groups, scale, 64, 64, c=c
        )
        ctx.save_for_backward(q, k, v, c)
        ctx.num_groups, ctx.scale = num_groups, scale
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, c = ctx.saved_tensors
        with torch.enable_grad():
            qd = q.detach().float().requires_grad_(True)
            kd = k.detach().float().requires_grad_(True)
            vd = v.detach().float().requires_grad_(True)
            cd = c.detach().float().requires_grad_(True)
            o = _kata_decay_ref(qd, kd, vd, cd, ctx.num_groups, ctx.scale)
            dq, dk, dv, dc = torch.autograd.grad(
                o, [qd, kd, vd, cd], do.float()
            )
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv.to(v.dtype),
            dc.to(c.dtype),
            None,
            None,
        )


def parallel_kata_attn_decay(q, k, v, c, num_groups=2, scale=None):
    """Decayed SPD attention: o_t = sum_{s<=t} exp(c_t-c_s)(q.k)^2 v_s / sum(...).
    c: (B,T,HQ) fp32 cumulative log-decay. Triton fwd + autograd-recompute bwd.
    """
    return _KataDecayFunction.apply(q, k, v, c, num_groups, scale)


def parallel_kata_attn_fwd(q, k, v, num_groups=4, scale=None, bQ=64, bK=64, cu_seqlens=None):
    """No-autograd wrapper around the forward kernel (used by inference/bench/vLLM).
    Pass cu_seqlens (n_seq+1,) for packed variable-length input (q,k,v batch 1)."""
    if scale is None:
        scale = 1.0 / math.sqrt(q.shape[-1] // num_groups)
    return parallel_kata_attn_fwd_impl(q, k, v, num_groups, scale, bQ, bK, cu_seqlens=cu_seqlens)


def parallel_kata_attn_bwd_triton(
    q, k, v, o, den, do, num_groups, scale, bQ=64, bK=64, cu_seqlens=None
):
    """Triton bwd dispatcher for M in {1, 2, 4}, MHA only (G=1).

    Falls back to the pytorch reference for other M or for GQA. With cu_seqlens
    (packed variable-length input) only M=1 is supported.
    """
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    do = do.contiguous()
    _kata_ensure_allocator()
    B, T, HQ, d_k = q.shape
    H = k.shape[2]
    d_v = v.shape[-1]
    M = num_groups
    if H != HQ or M not in (1, 2, 4):
        return parallel_kata_attn_bwd(
            q, k, v, o, den, do, num_groups, scale, bQ, bK
        )

    E = d_k // M
    dev = q.device
    delta = torch.empty(B * T * HQ, device=dev, dtype=torch.float32)
    NEL = triton.next_power_of_2(d_v)
    parallel_kata_attn_bwd_preprocess[(B * T * HQ,)](
        o.contiguous().view(-1, d_v),
        do.view(-1, d_v),
        delta,
        NEL=NEL,
        V=d_v,
        num_warps=4,
        num_stages=1,
    )
    delta = delta.view(B, T, HQ)

    dq = torch.empty(B, T, HQ, d_k, device=dev, dtype=q.dtype)
    dk = torch.empty(B, T, H, d_k, device=dev, dtype=k.dtype)
    dv = torch.empty(B, T, H, d_v, device=dev, dtype=v.dtype)

    if cu_seqlens is not None:
        if M != 1:
            raise NotImplementedError("varlen backward currently supports M=1")
        cu = cu_seqlens.to(device=dev, dtype=torch.int32)
        chunk_indices = _prepare_chunk_indices(cu, bQ)
        NT = chunk_indices.shape[0]
        grid = (1, NT, B * HQ)  # bQ == bK so query- and key-chunk grids coincide
        parallel_kata_attn_bwd_kernel_dq_M1.fn[grid](
            q, k, v, den, delta, do, dq, scale, 0,
            H=H, HQ=HQ, G=1, d_k=d_k, d_v=d_v, bQ=bQ, bK=bQ, bV=d_v,
            USE_TMA=False, VARLEN=True, cu_seqlens=cu, chunk_indices=chunk_indices,
            num_warps=4, num_stages=3,
        )
        parallel_kata_attn_bwd_kernel_dkdv_M1.fn[grid](
            q, k, v, den, delta, do, dk, dv, scale, 0,
            H=H, HQ=HQ, G=1, d_k=d_k, d_v=d_v, bQ=bQ, bK=bQ, bV=d_v,
            VARLEN=True, cu_seqlens=cu, chunk_indices=chunk_indices,
            num_warps=4, num_stages=3,
        )
        return dq, dk, dv

    NT = triton.cdiv(T, bQ)
    NS = triton.cdiv(T, bK)
    if M == 1:
        parallel_kata_attn_bwd_kernel_dq_M1[
            lambda meta: (1, triton.cdiv(T, meta["bQ"]), B * HQ)
        ](
            q,
            k,
            v,
            den,
            delta,
            do,
            dq,
            scale,
            T,
            H=H,
            HQ=HQ,
            G=1,
            d_k=d_k,
            d_v=d_v,
            bV=d_v,
            USE_TMA=_USE_TMA,
        )
        parallel_kata_attn_bwd_kernel_dkdv_M1[
            lambda meta: (1, triton.cdiv(T, meta["bK"]), B * HQ)
        ](
            q,
            k,
            v,
            den,
            delta,
            do,
            dk,
            dv,
            scale,
            T,
            H=H,
            HQ=HQ,
            G=1,
            d_k=d_k,
            d_v=d_v,
            bV=d_v,
        )
    elif M == 2:
        parallel_kata_attn_bwd_kernel_dq_M2[
            lambda meta: (1, triton.cdiv(T, meta["bQ"]), B * HQ)
        ](
            q,
            k,
            v,
            den,
            delta,
            do,
            dq,
            scale,
            T,
            H=H,
            HQ=HQ,
            G=1,
            d_k=d_k,
            d_v=d_v,
            bV=d_v,
            E=E,
            USE_TMA=False,  # dq-TMA regresses at M>=2 (per-group k-TMA); block_ptr is faster
        )
        parallel_kata_attn_bwd_kernel_dkdv_M2[
            lambda meta: (1, triton.cdiv(T, meta["bK"]), B * HQ)
        ](
            q,
            k,
            v,
            den,
            delta,
            do,
            dk,
            dv,
            scale,
            T,
            H=H,
            HQ=HQ,
            G=1,
            d_k=d_k,
            d_v=d_v,
            bV=d_v,
            E=E,
        )
    else:  # M == 4
        parallel_kata_attn_bwd_kernel_dq_M4[
            lambda meta: (1, triton.cdiv(T, meta["bQ"]), B * HQ)
        ](
            q,
            k,
            v,
            den,
            delta,
            do,
            dq,
            scale,
            T,
            H=H,
            HQ=HQ,
            G=1,
            d_k=d_k,
            d_v=d_v,
            bV=d_v,
            E=E,
            USE_TMA=False,  # dq-TMA regresses at M>=2 (per-group k-TMA); block_ptr is faster
        )
        parallel_kata_attn_bwd_kernel_dkdv_M4[
            lambda meta: (1, triton.cdiv(T, meta["bK"]), B * HQ)
        ](
            q,
            k,
            v,
            den,
            delta,
            do,
            dk,
            dv,
            scale,
            T,
            H=H,
            HQ=HQ,
            G=1,
            d_k=d_k,
            d_v=d_v,
            bV=d_v,
            E=E,
        )
    return dq, dk, dv


# =====================================================================
# Sum-SPD variant: same FlashAttention skeleton, score = Sum_{i,j} (q_i·k_j)²
# (M^2 inner products per (t,s) pair, vs concat's M).
# Matches the math used by paper KATA-SPD-4 (psi_packed variant="four_rank").
# =====================================================================


def parallel_kata_attn_sum_fwd_impl(q, k, v, num_groups, scale, bQ, bK, cu_seqlens=None):
    """Sum-SPD forward. See parallel_kata_attn_sum_fwd_kernel. Pass cu_seqlens
    (n_seq+1,) for packed variable-length input (q,k,v batch 1)."""
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    B, T, HQ, d_k = q.shape
    H = k.shape[2]
    d_v = v.shape[-1]
    assert HQ % H == 0
    G = HQ // H
    assert d_k % num_groups == 0
    M = num_groups
    E = d_k // M
    if scale is None:
        scale = 1.0 / math.sqrt(E)
    bV = d_v
    dev = q.device
    o = torch.empty(B, T, HQ, d_v, device=dev, dtype=v.dtype)
    den = torch.empty(B, T, HQ, device=dev, dtype=torch.float32)
    if cu_seqlens is not None:
        assert B == 1, "varlen expects packed batch dim 1"
        cu = cu_seqlens.to(device=dev, dtype=torch.int32)
        chunk_indices = _prepare_chunk_indices(cu, bQ)
        NT = chunk_indices.shape[0]
        parallel_kata_attn_sum_fwd_kernel.fn[(1, NT, B * HQ)](
            q, k, v, o, den, scale, 0,
            H=H, HQ=HQ, G=G, d_k=d_k, d_v=d_v, bV=bV, M=M, E=E, bQ=bQ, bK=bQ,
            USE_TMA=_USE_TMA, VARLEN=True, cu_seqlens=cu, chunk_indices=chunk_indices,
            num_warps=4, num_stages=3,
        )
        return o, den
    grid = lambda meta: (1, triton.cdiv(T, meta["bQ"]), B * HQ)
    parallel_kata_attn_sum_fwd_kernel[grid](
        q, k, v, o, den, scale, T,
        H=H, HQ=HQ, G=G, d_k=d_k, d_v=d_v, bV=bV, M=M, E=E,
        USE_TMA=_USE_TMA,
    )
    return o, den


def parallel_kata_attn_bwd_sum_torch(q, k, v, o, den, do, num_groups, scale):
    """Pytorch-reference bwd for sum-SPD attention.

    Materializes the (B, HQ, T, T, M, M) score tensor in fp32 → memory-heavy
    at T=2048 with M=4 (B*HQ*T²*M² fp32 = B*HQ*16M*64 bytes per layer).
    Use only for MQAR-scale correctness and small-T training; production
    bwd needs a Triton kernel (TODO).
    """
    B, T, HQ, d_k = q.shape
    H = k.shape[2]
    d_v = v.shape[-1]
    G = HQ // H
    M = num_groups
    E = d_k // M

    qf = q.float()
    kf = k.float()
    vf = v.float()
    dof = do.float()
    Df = den.float().clamp_min(1e-12)
    if G > 1:
        kf = (
            kf.unsqueeze(3)
            .expand(B, T, H, G, d_k)
            .reshape(B, T, HQ, d_k)
            .contiguous()
        )
        vf = (
            vf.unsqueeze(3)
            .expand(B, T, H, G, d_v)
            .reshape(B, T, HQ, d_v)
            .contiguous()
        )

    qg = qf.view(B, T, HQ, M, E)
    kg = kf.view(B, T, HQ, M, E)
    # qk[b,h,t,s,i,j] = scale * sum_e q_i[b,t,h,e] * k_j[b,s,h,e]
    qk = torch.einsum("bthie,bshje->bhtsij", qg, kg) * scale  # (B,HQ,T,T,M,M)
    A = (qk * qk).sum(dim=(-2, -1))  # (B, HQ, T, T)

    causal = torch.tril(torch.ones(T, T, device=q.device, dtype=torch.bool))
    A = A * causal.unsqueeze(0).unsqueeze(0)
    P = A / Df.permute(0, 2, 1).unsqueeze(-1)

    delta = (o.float() * dof).sum(-1)  # (B, T, HQ)
    delta = delta.permute(0, 2, 1)

    do_p = dof.permute(0, 2, 1, 3)  # (B, HQ, T, V)
    v_p = vf.permute(0, 2, 1, 3)
    dV = torch.einsum("bhts,bhtv->bhsv", P, do_p)  # (B, HQ, T, V)

    dN_V = torch.einsum("bhtv,bhsv->bhts", do_p, v_p)
    Df_bht = Df.permute(0, 2, 1)
    dA = (dN_V - delta.unsqueeze(-1)) / Df_bht.unsqueeze(-1)
    dA = dA * causal.unsqueeze(0).unsqueeze(0)

    # da[b,h,t,s,i,j] = 2 * qk_ij * dA[t,s]
    da = 2.0 * qk * dA.unsqueeze(-1).unsqueeze(-1)  # (B,HQ,T,T,M,M)

    # dq_i[t,e] = scale * sum_s sum_j da[t,s,i,j] * k_j[s,e]
    dQ = scale * torch.einsum("bhtsij,bshje->bthie", da, kg)  # (B,T,HQ,M,E)
    dQ = dQ.reshape(B, T, HQ, d_k).contiguous()

    # dk_j[s,e] = scale * sum_t sum_i da[t,s,i,j] * q_i[t,e]
    dK_full = scale * torch.einsum("bhtsij,bthie->bshje", da, qg)
    dK_full = dK_full.reshape(B, T, HQ, d_k)

    if G > 1:
        dK = dK_full.view(B, T, H, G, d_k).sum(3).contiguous()
        dV_t = dV.permute(0, 2, 1, 3).view(B, T, H, G, d_v).sum(3).contiguous()
    else:
        dK = dK_full.contiguous()
        dV_t = dV.permute(0, 2, 1, 3).contiguous()

    return dQ.to(q.dtype), dK.to(k.dtype), dV_t.to(v.dtype)


class ParallelKataAttnSumFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, v, num_groups, scale, bQ, bK, use_triton_bwd, cu_seqlens):
        if scale is None:
            scale = 1.0 / math.sqrt(q.shape[-1] // num_groups)
        o, den = parallel_kata_attn_sum_fwd_impl(
            q, k, v, num_groups, scale, bQ, bK, cu_seqlens=cu_seqlens
        )
        # Only Q, K, V, O, den persisted (no (T,T,M,M) score in HBM).
        # The bwd recomputes A and dA inside each Triton chunk in SRAM.
        ctx.save_for_backward(q, k, v, o, den)
        ctx.num_groups = num_groups
        ctx.scale = scale
        ctx.use_triton_bwd = use_triton_bwd
        ctx.cu_seqlens = cu_seqlens
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, o, den = ctx.saved_tensors
        H = k.shape[2]
        HQ = q.shape[2]
        if ctx.cu_seqlens is not None:
            raise NotImplementedError(
                "sum-SPD varlen backward not implemented; use forward-only "
                "parallel_kata_attn_sum_fwd_impl(..., cu_seqlens=...) or the "
                "concat variant parallel_kata_attn(..., cu_seqlens=...) for M=1 training"
            )
        if ctx.use_triton_bwd and H == HQ:
            if ctx.num_groups == 4:
                dq, dk, dv = parallel_kata_attn_sum_bwd_triton_M4(
                    q,
                    k,
                    v,
                    o,
                    den,
                    do.contiguous(),
                    ctx.scale,
                )
            elif ctx.num_groups == 2:
                dq, dk, dv = parallel_kata_attn_sum_bwd_triton_M2(
                    q,
                    k,
                    v,
                    o,
                    den,
                    do.contiguous(),
                    ctx.scale,
                )
            elif ctx.num_groups == 1:
                # M=1: sum == concat == single squared dot.
                dq, dk, dv = parallel_kata_attn_bwd_triton(
                    q,
                    k,
                    v,
                    o,
                    den,
                    do.contiguous(),
                    1,
                    ctx.scale,
                    32,
                    32,
                )
            else:
                dq, dk, dv = parallel_kata_attn_bwd_sum_torch(
                    q,
                    k,
                    v,
                    o,
                    den,
                    do.contiguous(),
                    ctx.num_groups,
                    ctx.scale,
                )
        else:
            dq, dk, dv = parallel_kata_attn_bwd_sum_torch(
                q,
                k,
                v,
                o,
                den,
                do.contiguous(),
                ctx.num_groups,
                ctx.scale,
            )
        return dq, dk, dv, None, None, None, None, None, None


def parallel_kata_attn_sum(
    q, k, v, num_groups=4, scale=None, bQ=64, bK=64, use_triton_bwd=True,
    cu_seqlens=None,
):
    """Autograd-wrapped sum-SPD quadratic kata-attention (fwd + bwd, Triton).

    fwd: `parallel_kata_attn_sum_fwd_kernel` — M² inner products per (t,s)
         tile, no psi in HBM.
    bwd (M=4): `parallel_kata_attn_sum_bwd_kernel_dq_M4` +
               `parallel_kata_attn_sum_bwd_kernel_dkdv_M4` — only Q, K, V, O,
               den read from HBM; A and dA recomputed in SRAM per chunk.
    bwd (M=1): falls back to the (mathematically identical) concat M=1 kernel.
    bwd (M=2, M=3, ... or GQA): pytorch reference (slow, OOMs at production B).
    cu_seqlens : packed variable-length forward (backward not yet supported).
    """
    return ParallelKataAttnSumFunction.apply(
        q, k, v, num_groups, scale, bQ, bK, use_triton_bwd, cu_seqlens
    )


def parallel_kata_attn_sum_bwd_triton_M4(q, k, v, o, den, do, scale):
    """Triton sum-SPD bwd, M=4, MHA only."""
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    do = do.contiguous()
    B, T, HQ, d_k = q.shape
    H = k.shape[2]
    d_v = v.shape[-1]
    assert H == HQ, "sum-SPD M=4 Triton bwd assumes MHA"
    M = 4
    E = d_k // M
    dev = q.device

    delta = torch.empty(B * T * HQ, device=dev, dtype=torch.float32)
    NEL = triton.next_power_of_2(d_v)
    parallel_kata_attn_bwd_preprocess[(B * T * HQ,)](
        o.contiguous().view(-1, d_v),
        do.view(-1, d_v),
        delta,
        NEL=NEL,
        V=d_v,
        num_warps=4,
        num_stages=1,
    )
    delta = delta.view(B, T, HQ)

    dq = torch.empty(B, T, HQ, d_k, device=dev, dtype=q.dtype)
    dk = torch.empty(B, T, H, d_k, device=dev, dtype=k.dtype)
    dv = torch.empty(B, T, H, d_v, device=dev, dtype=v.dtype)

    parallel_kata_attn_sum_bwd_kernel_dq_M4[
        lambda meta: (1, triton.cdiv(T, meta["bQ"]), B * HQ)
    ](
        q,
        k,
        v,
        den,
        delta,
        do,
        dq,
        scale,
        T,
        H=H,
        HQ=HQ,
        G=1,
        d_k=d_k,
        d_v=d_v,
        bV=d_v,
        E=E,
    )
    parallel_kata_attn_sum_bwd_kernel_dkdv_M4[
        lambda meta: (1, triton.cdiv(T, meta["bK"]), B * HQ)
    ](
        q,
        k,
        v,
        den,
        delta,
        do,
        dk,
        dv,
        scale,
        T,
        H=H,
        HQ=HQ,
        G=1,
        d_k=d_k,
        d_v=d_v,
        bV=d_v,
        E=E,
    )
    return dq, dk, dv


def parallel_kata_attn_sum_bwd_triton_M2(q, k, v, o, den, do, scale):
    """Triton sum-SPD bwd, M=2."""
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()
    do = do.contiguous()
    B, T, HQ, d_k = q.shape
    H = k.shape[2]
    d_v = v.shape[-1]
    assert H == HQ
    M = 2
    E = d_k // M
    dev = q.device

    delta = torch.empty(B * T * HQ, device=dev, dtype=torch.float32)
    NEL = triton.next_power_of_2(d_v)
    parallel_kata_attn_bwd_preprocess[(B * T * HQ,)](
        o.contiguous().view(-1, d_v),
        do.view(-1, d_v),
        delta,
        NEL=NEL,
        V=d_v,
        num_warps=4,
        num_stages=1,
    )
    delta = delta.view(B, T, HQ)
    dq = torch.empty(B, T, HQ, d_k, device=dev, dtype=q.dtype)
    dk = torch.empty(B, T, H, d_k, device=dev, dtype=k.dtype)
    dv = torch.empty(B, T, H, d_v, device=dev, dtype=v.dtype)

    parallel_kata_attn_sum_bwd_kernel_dq_M2[
        lambda meta: (1, triton.cdiv(T, meta["bQ"]), B * HQ)
    ](
        q,
        k,
        v,
        den,
        delta,
        do,
        dq,
        scale,
        T,
        H=H,
        HQ=HQ,
        G=1,
        d_k=d_k,
        d_v=d_v,
        bV=d_v,
        E=E,
    )
    parallel_kata_attn_sum_bwd_kernel_dkdv_M2[
        lambda meta: (1, triton.cdiv(T, meta["bK"]), B * HQ)
    ](
        q,
        k,
        v,
        den,
        delta,
        do,
        dk,
        dv,
        scale,
        T,
        H=H,
        HQ=HQ,
        G=1,
        d_k=d_k,
        d_v=d_v,
        bV=d_v,
        E=E,
    )
    return dq, dk, dv


def kata_quadratic_decode(q, k, v, num_groups, scale=None, is_sum=False, eps=1e-20):
    """KV-cache decode / cross SPD attention (torch). q (B,Tq,H,D) attends CAUSALLY to
    cached k,v (B,Tk,H,*): query i sits at absolute position (Tk-Tq)+i and attends keys
    0..that position. For incremental decode Tq=1 (new token vs Tk cached keys).

    Score: concat A[q,s]=sum_g (scale <q_g,k_g>)^2 ; sum A=sum_{g,h}(scale <q_g,k_h>)^2.
    Matches parallel_kata_attn_fwd exactly when Tq==Tk (full causal). Cheap at Tq=1, so
    used only for the decode step (the O(T^2) kernel handles prefill)."""
    B, Tq, H, D = q.shape
    Tk = k.shape[1]
    M = num_groups
    E = D // M
    if scale is None:
        scale = 1.0 / math.sqrt(E)
    qg = q.reshape(B, Tq, H, M, E).float()
    kg = k.reshape(B, Tk, H, M, E).float()
    if is_sum:
        qk = torch.einsum("bqhie,bkhje->bhqkij", qg, kg) * scale  # (B,H,Tq,Tk,M,M)
        A = (qk * qk).sum(dim=(-1, -2))  # (B,H,Tq,Tk)
    else:
        qk = torch.einsum("bqhme,bkhme->bhqkm", qg, kg) * scale  # (B,H,Tq,Tk,M)
        A = (qk * qk).sum(-1)  # (B,H,Tq,Tk)
    off = Tk - Tq
    qpos = torch.arange(Tq, device=q.device).view(Tq, 1) + off
    kpos = torch.arange(Tk, device=q.device).view(1, Tk)
    A = A.masked_fill((kpos > qpos).view(1, 1, Tq, Tk), 0.0)
    num = torch.einsum("bhqk,bkhd->bqhd", A, v.float())  # (B,Tq,H,Dv)
    den = A.sum(-1).transpose(1, 2).unsqueeze(-1)  # (B,Tq,H,1)
    return (num / (den + eps)).to(v.dtype)
