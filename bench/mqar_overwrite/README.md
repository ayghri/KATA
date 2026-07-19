# Matched-config MQAR + overwrite benchmark (KATA)

Controlled comparison of **Mamba2, DeltaNet, GatedDeltaNet, GLA** and the KATA variants
**concat, sum, gated, delta, gated-delta** (plus a Softmax reference) at a **matched
head_dim (=64) and num_heads (=2), d_model=128**, 2-layer hybrid(BaseConv, mixer) backbone.
Two benchmarks: MQAR length-extrapolation (`paper/tables/mqar.tex`) and repeated-key
overwrite (`paper/tables/overwrite.tex`).

Everything needed lives here; the harness is **unmodified official Zoology + a small patch**.

## Reproduce
```bash
LINATT=$(git rev-parse --show-toplevel)/repositories/flash-linear-attention/LinAtt   # this repo's LinAtt
bash setup.sh /path/to/work                 # clones official Zoology @ pinned commit + patches it
cd /path/to/work/zoology
export PYTHONPATH=.:$LINATT                  # so `import kata` resolves the production kernels
export ZOOLOGY_RESULTS_DIR=/path/to/results
python zoology/launch.py zoology/experiments/matched_mqar.py        # 30 runs
python zoology/launch.py zoology/experiments/matched_overwrite.py   # 30 runs
python $LINATT/bench/mqar_overwrite/collect.py $ZOOLOGY_RESULTS_DIR/matched_mqar
python $LINATT/bench/mqar_overwrite/collect.py $ZOOLOGY_RESULTS_DIR/matched_overwrite
```

## What the patch does (all in `setup.sh`)
1. strip the `head_first=` kwarg from gla/delta_net/gated_delta_net (fla>=0.5 dropped it);
2. make torchvision `StochasticDepth` optional;
3. make `causal_conv1d` optional so Mamba2 runs without a CUDA compile;
4. drop in `kata_matched.py` (mixers), `multiquery_ar_overwrite.py` (data), the JSON
   logger, and the two `matched_*` drivers.

Requires an env with torch + triton + fla; on Ampere (sm_80) triton 3.6 is fine (the KATA
TMA path is Hopper-gated). `pip install pydantic` if missing.
