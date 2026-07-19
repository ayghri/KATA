"""Aggregate a completed sweep's per-run JSON into best-of-LR accuracy, annotated with the
bf16 SSM-equivalent recurrent state size, and sorted by state (the comparison axis).

  python collect.py <results_dir>/<sweep_id> [--slices 128 256 512 768 1024]

state_bytes (bf16, 2 B/elem), NH=2 heads, d_v=d_head (expand_v=1):
  KATA cat-M : feat = M*E(E+1)/2, E=d_head/M               -> 2*h*feat*d_v
  KATA sum-M : feat = d_head(d_head+1)/2 (full sym. feature)-> 2*h*feat*d_v
  KATA delta : feat = d_head(d_head+1)/2                    -> 2*h*feat*d_v
  KATA gdk   : feat = M*E(E+1)/2 (M from _gdk_groups)       -> 2*h*feat*d_v
  DeltaNet/GatedDeltaNet/GLA (head_dim h): S in R^{h x h}   -> 2*NH*h*h
  Mamba2 (headdim h): S in R^{nheads x h x d_state}         -> 2*NH*h*128
  Softmax: growing 2dL KV cache (no fixed state)            -> reported as inf / *
"""
import sys, json, argparse, math
from pathlib import Path

NH, DV_EQ_H, DSTATE, BF16 = 2, True, 128, 2
KATA_DMODEL = 128  # softmax lives at head_dim 64, NH 2 -> d_model 128


def _gdk_groups(dh):
    for M in (16, 32, 64, 128):
        E = dh // M
        if E >= 1 and M * (E * (E + 1) // 2) <= 128:
            return M
    return dh


def state_bytes(name, lmax=4096):
    """Recurrent (SSM-equivalent) state in bytes, bf16, from the run name. For softmax this
    is the KV cache 2*d_model*L at the LONGEST evaluated sequence L=lmax (it has no fixed state)."""
    h = NH
    if name == "softmax":
        return BF16 * 2 * KATA_DMODEL * lmax  # KV cache (k+v) at longest L
    if name.startswith(("kata_", "gated_kata", "delta_kata", "gated_delta_kata")):
        dh = 64  # KATA lives at head_dim 64
        dv = dh
        if name.startswith("kata_cat_M"):
            M = int(name.split("_M")[1].split("_")[0]); E = dh // M; feat = M * (E * (E + 1) // 2)
        elif name.startswith("kata_sum_M"):
            M = int(name.split("_M")[1].split("_")[0]); E = dh // M; feat = E * (E + 1) // 2
        elif name.startswith("delta_kata_M"):
            M = int(name.split("_M")[1].split("_")[0]); E = dh // M; feat = M * (E * (E + 1) // 2)
        elif name.startswith("gated_kata_M"):
            M = int(name.split("_M")[1].split("_")[0]); E = dh // M; feat = M * (E * (E + 1) // 2)
        elif name == "gated_delta_kata":
            E = dh // 2; feat = 2 * (E * (E + 1) // 2)
        else:
            return None
        return BF16 * h * feat * dv
    # 1st-order baselines: name ends _h<head_dim>
    if "_h" in name:
        hd = int(name.split("_h")[1])
        nh = min(hd * NH, 256) // hd
        if name.startswith("mamba2"):
            return BF16 * nh * hd * DSTATE
        return BF16 * nh * hd * hd  # DeltaNet / GatedDeltaNet / GLA: S in R^{d_k x d_v}
    return None


# concat is the default score; KATA-M? == concat. Only sum-aggregated variants carry "-sum".
PRETTY = {"softmax": "Softmax attn.$^\\star$", "kata_cat_M1": "KATA-M1", "kata_cat_M2": "KATA-M2", "kata_cat_M2_rope": "KATA-M2+RoPE",
          "kata_cat_M4": "KATA-M4", "kata_sum_M2": "KATA-sum-M2", "kata_sum_M4": "KATA-sum-M4",
          "gated_kata_M2": "GatedKATA-M2", "delta_kata_M1": "DeltaKATA-M1", "delta_kata_M2": "DeltaKATA-M2",
          "gated_delta_kata": "GatedDeltaKATA"}
def pretty(n):
    if n in PRETTY: return PRETTY[n]
    if "_h" in n:
        base, hd = n.rsplit("_h", 1)
        nm = {"delta_net": "DeltaNet", "gated_delta_net": "Gated DeltaNet", "gla": "GLA",
              "mamba2": "Mamba2"}.get(base, base)
        return f"{nm} ($d_h{{=}}{hd}$)"
    return n


ap = argparse.ArgumentParser()
ap.add_argument("dir"); ap.add_argument("--slices", nargs="+", type=int, default=None)
ap.add_argument("--lmax", type=int, default=4096, help="longest eval seq (softmax KV cache): 4096 mqar / 3072 overwrite")
args = ap.parse_args()
d = Path(args.dir)
LMAX = args.lmax

agg, nparams = {}, {}
for jf in sorted(d.glob("*.json")):
    r = json.loads(jf.read_text())
    method = r["run_id"].rsplit("-lr", 1)[0]
    m = agg.setdefault(method, {})
    nparams[method] = r.get("num_parameters")
    for k, v in (r.get("best_per_slice") or {}).items():
        if "accuracy-" in k and v is not None:
            K = int(k.split("accuracy-")[-1]); m[K] = max(m.get(K, 0.0), float(v))

slices = args.slices or sorted({K for m in agg.values() for K in m})
rows = sorted(agg.keys(), key=lambda n: state_bytes(n, LMAX) or 0)
print(f"\n=== {d.name}: best-of-LR accuracy, sorted by state (slices=num_kv_pairs) ===")
hdr = f"{'method':22s} {'#params':>9s} {'state(B)':>10s}  " + " ".join(f"{K:>6d}" for K in slices)
print(hdr); print("-" * len(hdr))
for n in rows:
    st = state_bytes(n, LMAX); sts = (f"{st:,}*" if n == "softmax" else f"{st:,}")
    p = nparams.get(n); ps = f"{p:,}" if p else "-"
    cells = " ".join(f"{agg[n].get(K, float('nan')):6.3f}" for K in slices)
    print(f"{n:22s} {ps:>9s} {sts:>10s}  {cells}")

print("\n% LaTeX rows (sorted by state): method & #params & state & <accs>")
for n in rows:
    st = state_bytes(n, LMAX); ss = (f"{st:,}".replace(",", "{,}") + ("$^\\star$" if n == "softmax" else ""))
    p = nparams.get(n); ps = f"{p:,}".replace(",", "{,}") if p else "--"
    accs = " & ".join(f"{agg[n].get(K, float('nan')):.3f}" for K in slices)
    print(f"    {pretty(n):26s} & {ps} & {ss:>14s} & {accs} \\\\")
