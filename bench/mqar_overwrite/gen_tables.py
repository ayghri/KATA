"""Regenerate paper/tables/{mqar,overwrite}.tex from the current result JSONs. Rerun anytime
results land -- rows appear as methods complete, sorted by bf16 SSM-equivalent state.

  python gen_tables.py <results_root> <paper_tables_dir>
"""
import glob
import json
import sys

NH, DSTATE, KATA_DMODEL = 2, 128, 128
BF16 = 1  # report state as #dimensions (elements), precision-agnostic (float type is impl choice)
def _gdk(dh):
    for M in (16,32,64,128):
        E=dh//M
        if E>=1 and M*(E*(E+1)//2)<=128: return M
    return dh
def head_dim(name):
    if "_h" in name: return int(name.split("_h")[1])
    return 64  # softmax + all KATA variants live at head_dim 64

def state_b(name, lmax):
    # SSM-equivalent recurrent state S in R^{feat x d_v} per head, bf16. SPD feature dim:
    #   concat-M : M groups, each an E x E symmetric block   -> M * E(E+1)/2   (E=d_head/M)
    #   sum-M    : groups aggregate to ONE E x E symmetric    -> E(E+1)/2       (E=d_head/M)
    #   delta M1 : full head, E=d_head                        -> d_head(d_head+1)/2
    if name.startswith("softmax"): return BF16*2*KATA_DMODEL*lmax
    if name.startswith(("kata_","gated_kata","delta_kata","gated_delta_kata")):
        dh=64; dv=dh
        if name.startswith("kata_cat_M") or name.startswith("gated_kata_M"):
            M=int(name.split("_M")[1].split("_")[0]); E=dh//M; feat=M*(E*(E+1)//2)
        elif name.startswith("kata_sum_M"):
            M=int(name.split("_M")[1].split("_")[0]); E=dh//M; feat=E*(E+1)//2
        elif name.startswith("delta_kata_M"):
            M=int(name.split("_M")[1].split("_")[0]); E=dh//M; feat=M*(E*(E+1)//2)
        elif name=="gated_delta_kata":
            E=dh//2; feat=2*(E*(E+1)//2)
        else: return None
        return BF16*NH*feat*dv
    if "_h" in name:
        hd=int(name.split("_h")[1])
        nh=min(hd*NH,256)//hd
        return BF16*nh*hd*DSTATE if name.startswith("mamba2") else BF16*nh*hd*hd
    return None
# concat is the default score; KATA-M? == concat. Only sum-aggregated variants carry "-sum".
PRETTY={"softmax":"Softmax attn.","softmax_rope_t500":r"Softmax+RoPE ($\theta{=}500$)","softmax_rope_t10000":r"Softmax+RoPE ($\theta{=}10^4$)",
        "kata_cat_M1":"KATA-M1","kata_cat_M2":"KATA-M2","kata_cat_M2_rope":"KATA-M2+RoPE","kata_cat_M4":"KATA-M4",
        "kata_sum_M2":"KATA-sum-M2","kata_sum_M4":"KATA-sum-M4","gated_kata_M2":"GatedKATA-M2",
        "delta_kata_M1":"DeltaKATA-M1","delta_kata_M2":"DeltaKATA-M2","gated_delta_kata":"GatedDeltaKATA"}
def nm(n):
    if n in PRETTY: return PRETTY[n]
    if "_h" in n:
        b,hd=n.rsplit("_h",1)
        return {"delta_net":"DeltaNet","gated_delta_net":"Gated DeltaNet","gla":"GLA",
                "mamba2":"Mamba2","rwkv7":"RWKV7"}.get(b,b)
    return n

# 1st-order section display order (requested): GLA, DeltaNet, Mamba2, RWKV7, Gated DeltaNet
FAM_ORDER = {"gla":0, "delta_net":1, "mamba2":2, "rwkv7":3, "gated_delta_net":4}
def _fam(n): return n.rsplit("_h",1)[0]

def load(d):
    agg,npar={},{}
    for jf in sorted(glob.glob(f"{d}/*.json")):
        r=json.load(open(jf)); m=r["run_id"].rsplit("-lr",1)[0]
        npar[m]=r.get("num_parameters"); a=agg.setdefault(m,{})
        for k,v in (r.get("best_per_slice") or {}).items():
            if "accuracy-" in k and v is not None:
                K=int(k.split("accuracy-")[-1]); a[K]=max(a.get(K,0.0),float(v))
    return agg,npar

def _section(n):
    if n.startswith("softmax"): return 0  # attention reference (top): softmax +/- RoPE
    if "_h" in n: return 1               # 1st-order variants
    return 2                             # KATA variants

def table(d, lmax, slices, seq_labels, label, cap, colname, n_indist=0):
    """n_indist = number of leading slice columns that are in-distribution (a vertical rule and an
    in-dist/OOD header group are drawn after them). Highlighting is PER BLOCK: within each block and
    each column, the best value is bold+blue, the second-best is underlined. Blocks = each head-dim
    tier of the 1st-order section, and the whole KATA section. Softmax reference rows are unhighlighted."""
    agg,npar=load(d)
    ncol=len(slices)
    groups={0:[],1:[],2:[]}
    for n in agg: groups[_section(n)].append(n)
    groups[0].sort(key=lambda n: state_b(n,lmax) or 0)
    groups[1].sort(key=lambda n: (head_dim(n), FAM_ORDER.get(_fam(n), 9)))  # group by head dim, then family order
    groups[2].sort(key=lambda n: state_b(n,lmax) or 0)

    def block_of(n):                       # highlight block for a method (None = no highlight)
        s=_section(n)
        if s==1: return ("hd",head_dim(n)) # each head-dim tier is its own block
        if s==2: return ("kata",)          # the whole KATA section is one block
        return None                        # softmax reference rows
    blocks={}
    for n in agg:
        b=block_of(n)
        if b is not None: blocks.setdefault(b,[]).append(n)
    # per (block, column): (best, second) as rounded values, for bold+blue / underline
    rank={}
    for b,names in blocks.items():
        for K in slices:
            vs=sorted({round(agg[n][K],3) for n in names if agg[n].get(K) is not None}, reverse=True)
            rank[(b,K)]=(vs[0] if vs else None, vs[1] if len(vs)>1 else None)

    def colcols():
        if 0<n_indist<ncol: return "c"*n_indist+"|"+"c"*(ncol-n_indist)
        return "c"*ncol
    L=[]
    L.append(r"% requires \usepackage{xcolor} (best = bold+blue, second = underline)")
    L.append(r"\begin{table*}[t]\centering\footnotesize")
    L.append(r"  \begin{tabular}{l|c|rr|"+colcols()+"}")
    L.append(r"    \toprule")
    L.append(r"    \multirow{3}{*}{Method} & \multirow{3}{*}{$d_h$} & \multirow{3}{*}{\#params} & \multirow{3}{*}{state (\#dim)} & \multicolumn{%d}{c}{%s} \\"%(ncol,colname))
    L.append(r"    \cmidrule(lr){5-%d}"%(4+ncol))
    if 0<n_indist<ncol:  # in-dist | OOD grouping header + matching rule
        L.append(r"     & & & & \multicolumn{%d}{c|}{\emph{in-distribution}} & \multicolumn{%d}{c}{\emph{out-of-distribution}} \\"%(n_indist,ncol-n_indist))
        L.append(r"    \cmidrule(lr){5-%d}\cmidrule(lr){%d-%d}"%(4+n_indist,5+n_indist,4+ncol))
    else:                # all columns OOD
        L.append(r"     & & & & \multicolumn{%d}{c}{\emph{out-of-distribution (length extrapolation)}} \\"%(ncol,))
        L.append(r"    \cmidrule(lr){5-%d}"%(4+ncol))
    L.append("     & & & & "+" & ".join(seq_labels)+r" \\")
    def emit(n):
        st=state_b(n,lmax); sts=(f"{st:,}".replace(",","{,}"))+("$^\\star$" if n.startswith("softmax") else "")
        p=npar.get(n); ps=(f"{p:,}".replace(",","{,}") if p else "--")
        b=block_of(n); cells=[]
        for K in slices:
            v=agg[n].get(K)
            if v is None: cells.append(r"\dots"); continue
            top,second=rank.get((b,K),(None,None)) if b is not None else (None,None)
            rv=round(v,3)
            if top is not None and rv>=top-1e-9: cells.append(r"\textcolor{blue}{\textbf{%.3f}}"%v)
            elif second is not None and rv>=second-1e-9: cells.append(r"\underline{%.3f}"%v)
            else: cells.append("%.3f"%v)
        L.append(f"    {nm(n):26s} & {head_dim(n)} & {ps} & {sts} & "+" & ".join(cells)+r" \\")
    for g in (0,1,2):
        if not groups[g]: continue
        L.append(r"    \midrule")
        if g==1:  # 1st-order: sub-divide by head dim, keep family order within each block
            prev=None
            for n in groups[g]:
                hd=head_dim(n)
                if prev is not None and hd!=prev: L.append(r"    \cmidrule(lr){1-%d}"%(4+ncol))
                emit(n); prev=hd
        else:
            for n in groups[g]: emit(n)
    L.append(r"    \bottomrule")
    L.append(r"  \end{tabular}")
    L.append(r"  \caption{%s}"%cap)
    L.append(r"  \label{%s}"%label)
    L.append(r"\end{table*}")
    return "\n".join(L)+"\n"

root,pdir=sys.argv[1],sys.argv[2]
_LEGEND=(r" Within each block (each head-dim tier; the KATA group) the per-column best is "
    r"\textcolor{blue}{\textbf{bold blue}} and the second best is \underline{underlined}.")
MQ_CAP=(r"\textbf{MQAR length extrapolation at matched recurrent-state size.} Best-of-three "
    r"accuracy ($K_\text{train}{=}64$, $L_\text{train}{=}256$) up to $\mathbf{16\times}$ training. Every "
    r"evaluated length exceeds $L_\text{train}$, so all columns are out-of-distribution. "
    r"Rows sorted by SSM-equivalent state dimensionality (number of recurrent-state entries; precision is an implementation choice); the 1st-order baselines are swept over head "
    r"dimension ($d_h\in\{64,128,256\}$) so their state grows to match KATA's, which inflates "
    r"their parameter count while KATA holds $d{=}128$. KATA reaches far higher recall per dimension of "
    r"state \emph{and} per parameter. $^\star$Softmax keeps a growing KV cache of $2dL$ entries (shown at $L{=}4096$).")+_LEGEND
OW_CAP=(r"\textbf{Repeated-key overwrite at matched recurrent-state size.} Accuracy on the "
    r"two-write probe ($L\le3072$, $K_\text{train}\in\{4,8,16,32\}$), rows sorted by state. The $K{=}64$ "
    r"slice is at $L{=}512{=}L_\text{train}^{\max}$ (in-distribution length); $K\ge128$ are out-of-distribution "
    r"lengths. The content-based delta erase makes DeltaKATA near-perfect, while softmax needs a positional "
    r"signal (see RoPE rows) that fails to extrapolate. $^\star$Softmax KV cache of $2dL$ entries shown at $L{=}3072$.")+_LEGEND
open(f"{pdir}/mqar.tex","w").write(table(f"{root}/matched_mqar",4096,[128,256,512,768,1024],
    ["512","1024","2048","3072","4096"],"tab:mqar",MQ_CAP,r"Sequence length $L$",n_indist=0))
open(f"{pdir}/overwrite.tex","w").write(table(f"{root}/matched_overwrite",3072,[64,128,256,384],
    ["$K{=}64$","$K{=}128$","$K{=}256$","$K{=}384$"],"tab:overwrite",OW_CAP,r"Repeated keys $K$",n_indist=1))
print("wrote mqar.tex + overwrite.tex")
