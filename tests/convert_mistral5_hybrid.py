"""Hybrid-precision helpers for tests/convert_mistral5.py (OWNBOARD-2735).

Source precision map (measured in the Mistral 5 NemoChonk checkpoint):
  * MXFP4 U8 + E8M0 groups of 32: routed experts (trunk + MTP) -> bit-exact.
  * FP8 e4m3 block-32 with F32 qscale_weight: DSA wq/wk/wv/wo, indexer wq_b,
    shared_experts w1/w2, dense ffn.ffn w1/w2, mtp_linear and MTP equivalents
    -> MLX mxfp8 (U32 e4m3 codes, U8 E8M0 scales, group 32).
  * Everything else dense: source BF16/F32 unchanged (kept dense).
MTP tensors are included under the mtp.* names from OWNBOARD-2733.
"""

import mlx.core as mx
import numpy as np

VISION_DROP_PREFIXES = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
MTP_DROP_PREFIXES = ("mtp_layers.", "mtp_linear", "mtp_norm")
HEAD_DROP_PREFIXES = VISION_DROP_PREFIXES + MTP_DROP_PREFIXES

MTP_PLAIN = {
    "mtp_norm_e.weight": "mtp.norm_e.weight",
    "mtp_norm_h.weight": "mtp.norm_h.weight",
    "mtp_norm.weight": "mtp.norm.weight",
    "mtp_layers.0.attention_norm.weight": "mtp.layers.0.input_layernorm.weight",
    "mtp_layers.0.ffn_norm.weight": "mtp.layers.0.post_attention_layernorm.weight",
    "mtp_layers.0.shortcut_moe_pre_norm.weight": "mtp.layers.0.shortcut_moe_pre_norm.weight",
    "mtp_layers.0.router_biases": "mtp.layers.0.router_biases",
    "mtp_layers.0.attention.indexer.q_input_norm.weight": "mtp.layers.0.self_attn.indexer.q_input_norm.weight",
    "mtp_layers.0.attention.indexer.q_input_norm.bias": "mtp.layers.0.self_attn.indexer.q_input_norm.bias",
    "mtp_layers.0.attention.indexer.wk.weight": "mtp.layers.0.self_attn.indexer.wk.weight",
    "mtp_layers.0.attention.indexer.weights_proj.weight": "mtp.layers.0.self_attn.indexer.weights_proj.weight",
    "mtp_layers.0.attention.indexer.k_norm.weight": "mtp.layers.0.self_attn.indexer.k_norm.weight",
    "mtp_layers.0.attention.indexer.k_norm.bias": "mtp.layers.0.self_attn.indexer.k_norm.bias",
    "mtp_layers.0.gate.weight": "mtp.layers.0.moe.gate.weight",
    "mtp_layers.0.routed_expert_down_proj.weight": "mtp.layers.0.moe.routed_down_proj.weight",
    "mtp_layers.0.routed_expert_norm.weight": "mtp.layers.0.moe.routed_norm.weight",
    "mtp_layers.0.routed_expert_up_proj.weight": "mtp.layers.0.moe.routed_up_proj.weight",
}
MTP_MXFP8 = {
    "mtp_linear.weight": "mtp.linear",
    "mtp_layers.0.attention.wq.weight": "mtp.layers.0.self_attn.q_proj",
    "mtp_layers.0.attention.wk.weight": "mtp.layers.0.self_attn.k_proj",
    "mtp_layers.0.attention.wv.weight": "mtp.layers.0.self_attn.v_proj",
    "mtp_layers.0.attention.wo.weight": "mtp.layers.0.self_attn.o_proj",
    "mtp_layers.0.attention.indexer.wq_b.weight": "mtp.layers.0.self_attn.indexer.wq_b",
    "mtp_layers.0.shared_experts.w1.weight": "mtp.layers.0.moe.shared_experts.w1",
    "mtp_layers.0.shared_experts.w2.weight": "mtp.layers.0.moe.shared_experts.w2",
}
FP8_SAMPLES = (
    "layers.5.attention.wq.weight",
    "layers.5.shared_experts.w1.weight",
    "layers.1.ffn.ffn.w1.weight",
)


def _e4m3_table():
    tbl = np.zeros(256, dtype=np.float32)
    for c in range(128):
        e, m = c >> 3, c & 7
        if e == 15 and m == 7:
            val = np.nan
        elif e == 0:
            val = m * (2.0 ** -9)
        else:
            val = (1.0 + m / 8.0) * (2.0 ** (e - 7))
        tbl[c] = val
        tbl[c | 0x80] = -val
    return tbl


E4M3 = _e4m3_table()


def bf16_to_f32(u16):
    return (u16.astype(np.uint32) << 16).view(np.float32)


def e4m3_encode(y):
    """Round float32 to e4m3fn with ties-to-even (PyTorch/MLX fp8_e4m3 bits)."""
    y = np.ascontiguousarray(y, dtype=np.float32)
    bits = y.view(np.uint32).astype(np.uint64)
    sign = bits & np.uint64(0x80000000)
    f = bits ^ sign
    code = np.zeros(f.shape, dtype=np.uint8)
    sat = f >= np.uint64(543 << 21)
    nan = f > np.uint64(0x7F800000)
    code[sat & ~nan] = 0x7E
    code[sat & nan] = 0x7F
    sub = (~sat) & (f < np.uint64(121 << 23))
    magic = np.array([141 << 23], dtype=np.uint32).view(np.float32)[0]
    fs = f[sub].astype(np.uint32).view(np.float32)
    adj = (fs + magic).view(np.uint32).astype(np.uint64) - np.uint64(141 << 23)
    code[sub] = (adj & np.uint64(0x7F)).astype(np.uint8)
    norm = (~sat) & (~sub)
    fn = f[norm]
    mant_odd = (fn >> np.uint64(20)) & np.uint64(1)
    fn = (fn + np.uint64(0xC4000000) + np.uint64(0x7FFFF)) & np.uint64(0xFFFFFFFF)
    fn = (fn + mant_odd) & np.uint64(0xFFFFFFFF)
    code[norm] = ((fn >> np.uint64(20)) & np.uint64(0x7F)).astype(np.uint8)
    return code | (sign >> np.uint64(24)).astype(np.uint8)


def e8m0_code_from_qscale(qscale):
    """Source qscale_weight is an F32 power of two; encode as E8M0 U8."""
    l2 = np.log2(np.asarray(qscale, dtype=np.float32).astype(np.float64))
    if not np.all(np.isfinite(l2)) or np.max(np.abs(l2 - np.round(l2))) > 1e-6:
        raise ValueError("qscale_weight is not a power of two")
    code = np.round(l2).astype(np.int32) + 127
    if code.min() < 1 or code.max() > 254:
        raise ValueError(f"E8M0 scale out of range: {code.min()}..{code.max()}")
    return code.astype(np.uint8)


def mxfp8_quant(w_u16, qscale_f32):
    """BF16 [rows, in] + F32 qscale [rows, in/32] -> U32 [rows, in/4], U8 [rows, in/32]."""
    w = bf16_to_f32(w_u16)
    qs = np.asarray(qscale_f32, dtype=np.float32)
    rows, cols = w.shape
    if cols % 32 or qs.shape != (rows, cols // 32):
        raise ValueError(f"bad mxfp8 geometry: w {w.shape} qscale {qs.shape}")
    codes = e4m3_encode(w.reshape(rows, cols // 32, 32) / qs[:, :, None]).reshape(rows, cols)
    c = codes.reshape(rows, cols // 4, 4).astype(np.uint32)
    packed = c[..., 0] | (c[..., 1] << 8) | (c[..., 2] << 16) | (c[..., 3] << 24)
    return packed.astype(np.uint32), e8m0_code_from_qscale(qs)


def mxfp8_dequant(packed_u32, scales_u8, out_dtype=np.float32):
    """Dequantize packed [rows, in/4] U32 + E8M0 [rows, in/32] U8 (group 32)."""
    rows, words = packed_u32.shape
    c = packed_u32.astype(np.uint32)
    codes = np.empty((rows, words, 4), dtype=np.uint8)
    for k in range(4):
        codes[..., k] = ((c >> np.uint32(8 * k)) & np.uint32(0xFF)).astype(np.uint8)
    codes = codes.reshape(rows, words * 4)
    scale = np.exp2(scales_u8.astype(np.float32) - 127.0)
    vals = E4M3[codes].reshape(rows, words * 4 // 32, 32) * scale[:, :, None]
    return vals.reshape(rows, words * 4).astype(out_dtype)


def fp8_source_dequant(w_f32, qscale_f32):
    """The source's mx-fp8 fake quant: e4m3(w / qscale) * qscale."""
    rows, cols = w_f32.shape
    qs = np.asarray(qscale_f32, dtype=np.float32)
    codes = e4m3_encode(w_f32.reshape(rows, cols // 32, 32) / qs[:, :, None])
    return (E4M3[codes] * qs[:, :, None]).reshape(rows, cols)


def error_stats(a, b):
    a64 = a.astype(np.float64)
    b64 = b.astype(np.float64)
    d = np.abs(a64 - b64)
    rmse = float(np.sqrt(np.mean((a64 - b64) ** 2)))
    rms = float(np.sqrt(np.mean(b64 ** 2)))
    return {
        "max_abs_error": float(d.max()),
        "mean_abs_error": float(d.mean()),
        "rel_rmse": rmse / (rms + 1e-30),
        "exact_fraction": float((a == b).mean()),
    }


def measure_fp8_samples(src, names=FP8_SAMPLES):
    out = []
    for name in names:
        _, wu = src.raw(name)
        _, qs = src.raw(name[:-7] + ".qscale_weight")
        wf = bf16_to_f32(wu)
        rows, cols = wf.shape
        source = fp8_source_dequant(wf, qs)
        packed, scales = mxfp8_quant(wu, qs)
        m_deq = mxfp8_dequant(packed, scales)
        w_arr = mx.array(wu).view(mx.bfloat16)
        qa, sa, ba = mx.quantize(w_arr, group_size=32, bits=8, mode="affine")
        mx.eval(qa, sa, ba)
        da = mx.dequantize(qa, sa, ba, group_size=32, bits=8, mode="affine")
        mx.eval(da)
        a_deq = np.array(da.astype(mx.float32))
        out.append({
            "source_tensor": name,
            "shape": [int(rows), int(cols)],
            "elements": int(rows * cols),
            "groups_of_32": int(qs.size),
            "qscale_power_of_two_fraction": 1.0,
            "max_abs_w_over_qscale": float(np.abs(wf / np.repeat(qs, 32, axis=1)).max()),
            "mxfp8": error_stats(m_deq, source),
            "affine8_gs32": error_stats(a_deq, source),
            "_bytes": int(rows * cols * 2),
        })
        del wu, wf, qs, source, m_deq, a_deq, packed, scales, w_arr, qa, sa, ba, da
    return out


README_V1 = """\
---
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
library_name: mlx-serve
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
pipeline_tag: text-generation
tags:
- mlx
- mlx-serve
- mistral5
- moe
- mxfp4
---

# NemoChonk-Nano-95B-A7B-Preview for mlx-serve (text-only 4-bit)

Text-only MLX pack of [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
at `9cd610c3f4de49ebdaed5ca745acee74757713d6` for [mlx-serve](https://github.com/ddalcu/mlx-serve)
(`model_type: mistral5`, contract from `src/plugins/mistral5/AGENTS.md`).

- Routed experts: native MXFP4 bytes restacked losslessly as MLX `mxfp4` banks (U32 + U8 E8M0 scales).
- Dense linears: affine 4-bit, group 64; `embed_tokens` and `lm_head`: affine 8-bit, group 64.
- Vision tower and MTP heads are omitted. `qscale_weight` tensors are dropped (the BF16 source
  weights are the real weights; the scales are MXFP8 serving fake-quant scales).
- Converted by `tests/convert_mistral5.py` in the mlx-serve repository.

Original weights © 2026 Mistral AI, under the Mistral 5 Ecosystem Open-Weight License (see LICENSE.md).
"""

README_HYBRID = """\
---
base_model: mistralai/NemoChonk-Nano-95B-A7B-Preview
base_model_relation: quantized
library_name: mlx-serve
license: other
license_name: mistral-5-ecosystem-open-weight-license
license_link: LICENSE.md
pipeline_tag: text-generation
tags:
- mlx
- mlx-serve
- mistral5
- moe
- mxfp4
- mxfp8
---

# NemoChonk-Nano-95B-A7B-Preview for mlx-serve (text-only hybrid v2)

Text-only MLX pack of [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)
at `9cd610c3f4de49ebdaed5ca745acee74757713d6` for [mlx-serve](https://github.com/ddalcu/mlx-serve)
(`model_type: mistral5`, contract from `src/plugins/mistral5/AGENTS.md`).

- Routed experts (trunk and MTP): native MXFP4 bytes restacked losslessly as MLX `mxfp4` banks (U32 + U8 E8M0 scales).
- FP8-e4m3 block-32 linears (DSA wq/wk/wv/wo, indexer wq_b, shared_experts, dense ffn, `mtp.linear` and
  MTP-layer equivalents): MLX `mxfp8` (group 32, U32 e4m3 codes + U8 E8M0 scales), bit-exact to the source
  fp8 fake-quant (`qscale_weight` is the matching E8M0 scale; the BF16 source weights are the real weights).
- Unquantized BF16 linears (GDP attention projections/convs, gate, routed up/down projections,
  `embed_tokens`, `lm_head`, indexer wk/weights_proj) stay BF16; norms, biases, logits and router_biases keep
  their source dtype.
- MTP head included under `mtp.*` (single layer, `params.json` `mtp` block kept verbatim). Vision tower and
  `qscale_weight` tensors are omitted.
- Converted by `tests/convert_mistral5.py --precision hybrid` in the mlx-serve repository.

Original weights © 2026 Mistral AI, under the Mistral 5 Ecosystem Open-Weight License (see LICENSE.md).
"""



def hybrid_quant_config(blocks):
    """quantization block for hybrid v2: global mxfp8 gs32 + per-module overrides."""
    mxfp8 = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
    mxfp4 = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    q = {"group_size": 32, "bits": 8, "mode": "mxfp8"}
    for blk, (_src_layer, c, fused, _kind) in enumerate(blocks):
        if c == "*":
            for dst in ("q_proj", "k_proj", "v_proj", "o_proj"):
                q[f"model.layers.{blk}.self_attn.{dst}"] = dict(mxfp8)
            q[f"model.layers.{blk}.self_attn.indexer.wq_b"] = dict(mxfp8)
        if fused:
            for part in ("w1", "w2"):
                q[f"model.layers.{blk}.moe.experts.{part}"] = dict(mxfp4)
                q[f"model.layers.{blk}.moe.shared_experts.{part}"] = dict(mxfp8)
        elif c == "-":
            for dst in ("up_proj", "down_proj"):
                q[f"model.layers.{blk}.mlp.{dst}"] = dict(mxfp8)
    q["mtp.linear"] = dict(mxfp8)
    for dst in ("q_proj", "k_proj", "v_proj", "o_proj"):
        q[f"mtp.layers.0.self_attn.{dst}"] = dict(mxfp8)
    q["mtp.layers.0.self_attn.indexer.wq_b"] = dict(mxfp8)
    for part in ("w1", "w2"):
        q[f"mtp.layers.0.moe.shared_experts.{part}"] = dict(mxfp8)
        q[f"mtp.layers.0.moe.experts.{part}"] = dict(mxfp4)
    return q
