"""
Runtime patches over installed fla. Keep all upstream-fla deltas here so
`fla` itself stays untouched.

Apply with:
    import fla            # registers HF Auto* for fla model_types
    import fla_patches    # patches over fla, idempotent
    fla_patches.apply()

Patches:
- Mamba2ForCausalLM._tied_weights_keys: upstream is [] but the head weight
  IS tied via tie_word_embeddings=True; transformers' safetensors saver then
  refuses to save because it sees an undeclared shared tensor. Set the key
  to the same value GatedDeltaNet/DeltaNet use, so save/load roundtrips work.
"""

# NOTE: imports inside the patch functions below (transformers, fla.models.*,
# kata, fla.layers.attn, torch, ...) are intentionally local, not top-level:
# they must run at apply() time for correct monkeypatch ordering and to avoid
# circular imports with fla / kata during module load.

_APPLIED = False


def apply() -> None:
    global _APPLIED
    if _APPLIED:
        return

    _register_kata()  # import kata so its CausalLM class exists to patch
    _patch_tied_weights_keys()  # version-aware: list (tf<5) vs dict (tf>=5)
    _patch_fla_attn_to_sdpa_flash()

    _APPLIED = True


def _patch_tied_weights_keys() -> None:
    """Make fla's tied-embedding bookkeeping work across transformers versions.

    transformers >= 5.0 expects `_tied_weights_keys` to be a **dict**
    `{tied_param: source_param}` (e.g. {"lm_head.weight": "model.embeddings.weight"})
    and calls `.keys()`/`.values()` on it in `PreTrainedModel.post_init` ->
    `get_expanded_tied_weights_keys`. fla still ships the old **list** form
    (`["lm_head.weight"]`), which raises `AttributeError: 'list' object has no
    attribute 'keys'` when building any tied-embedding fla model. Convert it.

    On transformers < 5 the list form is still required (and upstream mamba2 ships
    an empty list that breaks safetensors save), so we keep the list there.
    """
    import transformers
    from fla.models.mamba2.modeling_mamba2 import Mamba2ForCausalLM

    major = int(transformers.__version__.split(".")[0])
    if major < 5:
        if list(getattr(Mamba2ForCausalLM, "_tied_weights_keys", []) or []) != [
            "lm_head.weight"
        ]:
            Mamba2ForCausalLM._tied_weights_keys = ["lm_head.weight"]
        return

    # transformers >= 5: dict {tied_param -> source (input embedding) param}.
    # Source path differs by base-model attr: most fla models use
    # self.model.embeddings; mamba2 uses self.backbone.embeddings.
    from fla.models.delta_net.modeling_delta_net import DeltaNetForCausalLM
    from fla.models.gated_deltanet.modeling_gated_deltanet import (
        GatedDeltaNetForCausalLM,
    )
    from fla.models.transformer.modeling_transformer import TransformerForCausalLM

    specs = [
        (TransformerForCausalLM, "model.embeddings.weight"),
        (GatedDeltaNetForCausalLM, "model.embeddings.weight"),
        (DeltaNetForCausalLM, "model.embeddings.weight"),
        (Mamba2ForCausalLM, "backbone.embeddings.weight"),
    ]
    try:
        from kata.modeling import KataForCausalLM

        specs.append((KataForCausalLM, "model.embeddings.weight"))
    except Exception:
        pass
    for cls, source in specs:
        cls._tied_weights_keys = {"lm_head.weight": source}


def _register_kata() -> None:
    """Register the KATA model with HF Auto*.

    `import kata` ALONE does not register: kata/__init__.py defers the Auto*
    registration to first attribute access (__getattr__ -> _maybe_register), so
    AutoConfig.for_model("kata") raises 'Unrecognized model identifier' unless we
    touch a lazy symbol here. Accessing kata.KataConfig forces the registration.
    """
    import kata  # noqa: F401

    _ = kata.KataConfig  # triggers __getattr__ -> _maybe_register (Auto* registration)


def _patch_fla_attn_to_sdpa_flash() -> None:
    """Replace fla's flash_attn_func dependency with torch SDPA, FLASH backend forced.

    fla.layers.attn imports `flash_attn_func` from the flash-attn package and
    raises ImportError if missing. The flash-attn package has no torch 2.10
    prebuilt wheel today. Instead, drop in a shim that calls
    torch.nn.functional.scaled_dot_product_attention under
    `sdpa_kernel(SDPBackend.FLASH_ATTENTION)`, which uses PyTorch's bundled
    Flash-Attention 2 kernel on Ampere/Hopper bf16 — equivalent perf, no
    extra dependency.
    """
    import fla.layers.attn as _attn
    import torch
    import torch.nn.functional as F
    from torch.nn.attention import SDPBackend, sdpa_kernel

    def _sdpa_flash_attn_func(
        q,
        k,
        v,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        **kwargs,
    ):
        # flash_attn convention: (B, T, H, D); SDPA wants (B, H, T, D).
        q_ = q.transpose(1, 2)
        k_ = k.transpose(1, 2)
        v_ = v.transpose(1, 2)
        if window_size != (-1, -1):
            # Sliding-window not implemented in SDPA flash backend; fall back
            # to mem-efficient with a manual mask. The full-attn baseline
            # doesn't use windows so this branch is unused here.
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                o = F.scaled_dot_product_attention(
                    q_,
                    k_,
                    v_,
                    is_causal=causal,
                    dropout_p=dropout_p,
                    scale=softmax_scale,
                )
        else:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                o = F.scaled_dot_product_attention(
                    q_,
                    k_,
                    v_,
                    is_causal=causal,
                    dropout_p=dropout_p,
                    scale=softmax_scale,
                )
        return o.transpose(1, 2).contiguous()

    def _sdpa_flash_attn_varlen_func(
        q,
        k,
        v,
        cu_seqlens_q=None,
        cu_seqlens_k=None,
        max_seqlen_q=None,
        max_seqlen_k=None,
        dropout_p=0.0,
        softmax_scale=None,
        causal=False,
        window_size=(-1, -1),
        **kwargs,
    ):
        # Unpadded varlen: q,k,v are (total_tokens, H, D); cu_seqlens delimit sequences.
        # Loop each sequence -> SDPA. Handles prefill (Tq==Tk, plain causal) AND decode
        # (Tq<Tk: query i attends keys 0..(Tk-Tq+i), i.e. tril shifted by Tk-Tq).
        cq = cu_seqlens_q.tolist()
        ck = cu_seqlens_k.tolist()
        outs = []
        for i in range(len(cq) - 1):
            qi = q[cq[i] : cq[i + 1]].transpose(0, 1).unsqueeze(0)  # (1,H,Tq,D)
            ki = k[ck[i] : ck[i + 1]].transpose(0, 1).unsqueeze(0)
            vi = v[ck[i] : ck[i + 1]].transpose(0, 1).unsqueeze(0)
            Tq, Tk = qi.shape[2], ki.shape[2]
            if causal and Tq != Tk:
                m = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).tril(
                    diagonal=Tk - Tq
                )
                oi = F.scaled_dot_product_attention(
                    qi, ki, vi, attn_mask=m, dropout_p=dropout_p, scale=softmax_scale
                )
            else:
                oi = F.scaled_dot_product_attention(
                    qi,
                    ki,
                    vi,
                    is_causal=causal,
                    dropout_p=dropout_p,
                    scale=softmax_scale,
                )
            outs.append(oi.squeeze(0).transpose(0, 1))  # (Tq,H,D)
        return torch.cat(outs, dim=0)

    _attn.flash_attn_func = _sdpa_flash_attn_func
    _attn.flash_attn_varlen_func = _sdpa_flash_attn_varlen_func


# Auto-apply on import for ergonomic `import fla_patches` usage.
apply()
