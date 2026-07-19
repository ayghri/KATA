import triton

# NOTE: bK MUST be <= bQ. The fwd kernel's phase-1 loop `range(0, idx_q*bQ, bK)` treats a
# full bK-key block as strictly-earlier-than the bQ-query block (no causal mask); when bK>bQ
# that block straddles the causal diagonal, so the mask is violated and the output is WRONG
# (measured 0.1-0.17 rel). bK>bQ configs are also never optimal (fewer query rows per key
# load). Keep bK<=bQ only.
FWD_CONFIGS = [
    # 32x32
    triton.Config({"bQ": 32, "bK": 32}, num_warps=4, num_stages=1),
    triton.Config({"bQ": 32, "bK": 32}, num_warps=4, num_stages=2),
    triton.Config({"bQ": 32, "bK": 32}, num_warps=4, num_stages=3),
    # 64x32
    triton.Config({"bQ": 64, "bK": 32}, num_warps=4, num_stages=1),
    triton.Config({"bQ": 64, "bK": 32}, num_warps=4, num_stages=2),
    # 64x64
    triton.Config({"bQ": 64, "bK": 64}, num_warps=4, num_stages=1),
    triton.Config({"bQ": 64, "bK": 64}, num_warps=4, num_stages=2),
    triton.Config({"bQ": 64, "bK": 64}, num_warps=4, num_stages=3),
    triton.Config({"bQ": 64, "bK": 64}, num_warps=8, num_stages=1),
    triton.Config({"bQ": 64, "bK": 64}, num_warps=8, num_stages=2),
    # 128x64
    triton.Config({"bQ": 128, "bK": 64}, num_warps=8, num_stages=1),
    triton.Config({"bQ": 128, "bK": 64}, num_warps=8, num_stages=2),
    # 128x128
    triton.Config({"bQ": 128, "bK": 128}, num_warps=8, num_stages=1),
    triton.Config({"bQ": 128, "bK": 128}, num_warps=8, num_stages=2),
]

# Bwd kernels carry more live tiles per program (per-group dq/dk
# accumulators); SRAM-friendly configs first.
BWD_CONFIGS = [
    # 16x16 (most conservative)
    triton.Config({"bQ": 16, "bK": 16}, num_warps=4, num_stages=1),
    triton.Config({"bQ": 32, "bK": 16}, num_warps=4, num_stages=1),
    triton.Config({"bQ": 16, "bK": 32}, num_warps=4, num_stages=1),
    # 32x32
    triton.Config({"bQ": 32, "bK": 32}, num_warps=4, num_stages=1),
    triton.Config({"bQ": 32, "bK": 32}, num_warps=4, num_stages=2),
    triton.Config({"bQ": 32, "bK": 32}, num_warps=8, num_stages=1),
    # 32x64 / 64x32
    triton.Config({"bQ": 32, "bK": 64}, num_warps=4, num_stages=1),
    triton.Config({"bQ": 64, "bK": 32}, num_warps=4, num_stages=1),
    # 64x64
    triton.Config({"bQ": 64, "bK": 64}, num_warps=4, num_stages=1),
    triton.Config({"bQ": 64, "bK": 64}, num_warps=4, num_stages=2),
    triton.Config({"bQ": 64, "bK": 64}, num_warps=8, num_stages=1),
    triton.Config({"bQ": 64, "bK": 64}, num_warps=8, num_stages=2),
    # 128x64 / 64x128 (may OOR on smaller SRAM; Triton drops)
    triton.Config({"bQ": 128, "bK": 64}, num_warps=8, num_stages=1),
    triton.Config({"bQ": 64, "bK": 128}, num_warps=8, num_stages=1),
    triton.Config({"bQ": 128, "bK": 128}, num_warps=8, num_stages=1),
]

# depends on head-dim and group count, not on T (per-program work is T-independent),
# so keying on T forces a full autotune sweep for every distinct sequence length --
# which makes eval/generation (variable/growing T) crawl, especially on A100 where
# each sweep is slower. Tune once per (d_k, d_v, M/E) and reuse across all lengths.
FWD_KEY = ["d_k", "d_v", "M"]
BWD_KEY_M1 = ["d_k", "d_v"]
BWD_KEY_ME = ["d_k", "d_v", "E"]
