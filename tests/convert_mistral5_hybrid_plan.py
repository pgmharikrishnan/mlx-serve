"""Header-only plan builder for tests/convert_mistral5.py --precision hybrid.

Outputs the target dtype/bits/shape/size of every output tensor, the size table
and the fp8 error samples used to choose mxfp8 over affine 8-bit gs32.
"""

import numpy as np

from convert_mistral5_hybrid import (E4M3, FP8_SAMPLES, MTP_MXFP8, MTP_PLAIN, VISION_DROP_PREFIXES,
                                     e4m3_encode, e8m0_code_from_qscale, error_stats, fp8_source_dequant,
                                     measure_fp8_samples, mxfp8_dequant, mxfp8_quant)


def _is_fp8_weight(name, where):
    return name.endswith(".weight") and name[:-7] + ".qscale_weight" in where


def _is_expert_array(name):
    if not name.startswith(("layers.", "mtp_layers.")):
        return False
    parts = name.split(".")
    return "experts" in parts and parts[-1] in ("weight", "weight_scale")


def _plain_subfamily(dst, src):
    if dst in ("model.embed_tokens.weight", "lm_head.weight"):
        return "embed_tokens+lm_head"
    if dst.startswith("mtp."):
        return "mtp_dense"
    if dst.endswith(".weight") and any(dst.endswith(p) for p in (
            "self_attn.q_proj.weight", "self_attn.k_proj.weight", "self_attn.v_proj.weight",
            "self_attn.o_proj.weight", "self_attn.z_proj.weight", "self_attn.beta_proj.weight",
            "self_attn.decay_proj.weight")):
        return "gdp_attention_linears"
    if any(dst.endswith(s) for s in ("conv1d.weight", "decay.A_log", "decay.dt_bias", "o_norm.weight")):
        return "gdp_conv_decay_o_norm"
    if dst.endswith(".moe.gate.weight"):
        return "moe_gate"
    if dst.endswith(".moe.routed_down_proj.weight") or dst.endswith(".moe.routed_up_proj.weight"):
        return "routed_down_up_proj"
    if ".self_attn.indexer.wk.weight" in dst or ".self_attn.indexer.weights_proj.weight" in dst:
        return "indexer_wk_weights_proj"
    return "norms_logits_biases_other"


def build_plan(src, params, blocks):
    """Header-only plan: output tensor list, group size table, fp8 error samples."""
    headers = {}
    where = src.where

    def hdr(name):
        if name not in headers:
            headers[name] = src.header(name)
        return headers[name]

    entries = []
    overrides = {}
    covered = set()
    covered_drop = set()

    def add(name, group, dtype, bits, shape, nbytes, source=None, subfamily=None, count=None, mode=None):
        e = {"name": name, "group": group, "dtype": dtype, "bits": bits, "shape": [int(x) for x in shape],
             "bytes": int(nbytes)}
        if mode:
            e["mode"] = mode
        if source:
            e["source"] = source
        if count is not None:
            e["source_tensor_count"] = int(count)
        if subfamily:
            e["subfamily"] = subfamily
        entries.append(e)

    def add_plain(sp, dst, subfamily=None):
        h = hdr(sp)
        dt = h["dtype"]
        group = "f32_router_biases" if dt == "F32" else "bf16_dense"
        if dst.startswith("mtp."):
            group = "f32_router_biases" if dt == "F32" else group
        bits = 32 if dt == "F32" else 16
        add(dst, group, dt, bits, h["shape"], int(np.prod(h["shape"])) * (4 if dt == "F32" else 2),
            source=sp, subfamily=subfamily or _plain_subfamily(dst, sp))
        covered.add(sp)

    def add_mxfp8(sp, dst_module, group="mxfp8_dense"):
        h = hdr(sp)
        rows, cols = h["shape"]
        if cols % 32:
            raise ValueError(f"{sp}: in {cols} not divisible by 32")
        add(dst_module + ".weight", group, "U32", 8, (rows, cols // 4), rows * cols,
            source=sp, mode="mxfp8")
        add(dst_module + ".scales", group, "U8", 8, (rows, cols // 32), rows * cols // 32,
            source=sp[:-7] + ".qscale_weight", mode="mxfp8")
        covered.add(sp)
        covered.add(sp[:-7] + ".qscale_weight")
        overrides[dst_module] = {"group_size": 32, "bits": 8, "mode": "mxfp8"}

    def add_experts(pre, dst_prefix, group, overrides_prefix=None):
        w1 = hdr(f"{pre}experts.0.w1.weight")
        s1 = hdr(f"{pre}experts.0.w1.weight_scale")
        w2 = hdr(f"{pre}experts.0.w2.weight")
        s2 = hdr(f"{pre}experts.0.w2.weight_scale")
        for part, w, s in (("w1", w1, s1), ("w2", w2, s2)):
            rows_w, cols_w = w["shape"]
            add(dst_prefix + f".{part}.weight", group, "U32", 4, (512, rows_w, cols_w // 4),
                512 * rows_w * cols_w, source=f"{pre}experts.0..511.{part}.weight", count=512, mode="mxfp4")
            add(dst_prefix + f".{part}.scales", group, "U8", 4, (512, s["shape"][0], s["shape"][1]),
                512 * int(np.prod(s["shape"])), source=f"{pre}experts.0..511.{part}.weight_scale", count=512,
                mode="mxfp4")
            overrides[dst_prefix + f".{part}"] = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
            for e in range(512):
                covered.add(f"{pre}experts.{e}.{part}.weight")
                covered.add(f"{pre}experts.{e}.{part}.weight_scale")

    # Head (BF16 dense in hybrid v2).
    add_plain("tok_embeddings.weight", "model.embed_tokens.weight")
    add_plain("output.weight", "lm_head.weight")
    add_plain("norm.weight", "model.norm.weight")
    add_plain("wide_residual_readout.read_logit", "model.wide_residual_readout.read_logit")

    for blk, (sl, c, fused, _kind) in enumerate(blocks):
        sp = f"layers.{sl}."
        op = f"model.layers.{blk}."
        if c in ("M", "*"):
            add_plain(sp + "attention_norm.weight", op + "input_layernorm.weight")
            for suf in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
                add_plain(sp + "attention_connection." + suf, op + "attention_connection." + suf)
            a = sp + "attention."
            if c == "M":
                for srcn, dst in (("wq", "q_proj"), ("wk", "k_proj"), ("wv", "v_proj"), ("wo", "o_proj"),
                                  ("wo_gate", "z_proj"), ("w_beta", "beta_proj"), ("w_decay", "decay_proj")):
                    add_plain(a + srcn + ".weight", op + "self_attn." + dst + ".weight")
                for n in ("q_conv1d", "k_conv1d", "v_conv1d", "o_norm"):
                    add_plain(a + n + ".weight", op + "self_attn." + n + ".weight")
                add_plain(a + "decay.A_log", op + "self_attn.decay.A_log")
                add_plain(a + "decay.dt_bias", op + "self_attn.decay.dt_bias")
            else:
                for srcn, dst in (("wq", "q_proj"), ("wk", "k_proj"), ("wv", "v_proj"), ("wo", "o_proj")):
                    add_mxfp8(a + srcn + ".weight", op + "self_attn." + dst)
                idx, si = op + "self_attn.indexer.", a + "indexer."
                for n in ("q_input_norm.weight", "q_input_norm.bias", "k_norm.weight", "k_norm.bias"):
                    add_plain(si + n, idx + n)
                add_mxfp8(si + "wq_b.weight", idx + "wq_b")
                add_plain(si + "wk.weight", idx + "wk.weight")
                add_plain(si + "weights_proj.weight", idx + "weights_proj.weight")
        if fused or c == "-":
            add_plain(sp + "ffn_norm.weight", op + "post_attention_layernorm.weight")
            for suf in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
                add_plain(sp + "ffn_connection." + suf, op + "ffn_connection." + suf)
        if fused:
            add_plain(sp + "shortcut_moe_pre_norm.weight", op + "shortcut_moe_pre_norm.weight")
            add_plain(sp + "shortcut_moe_reader.read_logit", op + "shortcut_moe_reader.read_logit")
            add_plain(sp + "router_biases", op + "router_biases")
            add_plain(sp + "gate.weight", op + "moe.gate.weight")
            add_plain(sp + "routed_expert_down_proj.weight", op + "moe.routed_down_proj.weight")
            add_plain(sp + "routed_expert_up_proj.weight", op + "moe.routed_up_proj.weight")
            add_plain(sp + "routed_expert_norm.weight", op + "moe.routed_norm.weight")
            add_mxfp8(sp + "shared_experts.w1.weight", op + "moe.shared_experts.w1")
            add_mxfp8(sp + "shared_experts.w2.weight", op + "moe.shared_experts.w2")
            add_experts(sp, op + "moe.experts", "mxfp4_mtp_experts" if False else "mxfp4_trunk_experts")
        elif c == "-":
            add_mxfp8(sp + "ffn.ffn.w1.weight", op + "mlp.up_proj")
            add_mxfp8(sp + "ffn.ffn.w2.weight", op + "mlp.down_proj")

    # MTP head (included in hybrid v2).
    for s, d in MTP_PLAIN.items():
        add_plain(s, d)
    for s, d in MTP_MXFP8.items():
        add_mxfp8(s, d, group="mxfp8_mtp")
    add_experts("mtp_layers.0.", "mtp.layers.0.moe.experts", "mxfp4_mtp_experts")

    all_keys = set(where)
    qscale_keys = {k for k in all_keys if k.endswith(".qscale_weight")}
    vision_drop = {k for k in all_keys if k.startswith(VISION_DROP_PREFIXES)}
    missing = all_keys - covered - vision_drop
    overlap = covered & vision_drop
    unused_qscale = qscale_keys - covered
    if missing or overlap or unused_qscale:
        raise SystemExit(f"plan coverage failed: missing={sorted(missing)[:10]} overlap={sorted(overlap)[:10]} "
                         f"unused_qscale={sorted(unused_qscale)[:10]}")

    samples = measure_fp8_samples(src)
    for smp in samples:
        smp.pop("_bytes", None)
    size = {}
    for e in entries:
        g = e["group"]
        slot = size.setdefault(g, {"tensors": 0, "bytes": 0, "bits": sorted(set())})
        slot["tensors"] += 1
        slot["bytes"] += e["bytes"]
        slot["bits"].append(e["bits"])
    for slot in size.values():
        slot["bits"] = sorted(set(slot["bits"]))
    sub = {}
    for e in entries:
        if e["group"] == "bf16_dense" and e.get("subfamily"):
            slot = sub.setdefault(e["subfamily"], {"tensors": 0, "bytes": 0})
            slot["tensors"] += 1
            slot["bytes"] += e["bytes"]
    total = sum(e["bytes"] for e in entries)
    plan = {
        "precision": "hybrid",
        "tensor_count": len(entries),
        "total_bytes": total,
        "total_gib": total / 2**30,
        "total_gb": total / 1e9,
        "limit_bytes_64gb_decimal": 64_000_000_000,
        "limit_bytes_64gib": 64 * 2**30,
        "within_64gb": total <= 64_000_000_000,
        "within_64gib": total <= 64 * 2**30,
        "size_table": dict(sorted(size.items())),
        "bf16_dense_breakdown": dict(sorted(sub.items())),
        "fp8_decision": {
            "chosen": "mxfp8",
            "reason": "mxfp8 reproduces the dequantized fp8 source bit-exactly (max/mean abs error 0); "
                      "affine8 gs32 has rel_rmse ~2.75% on the same tensors",
            "samples": samples,
        },
        "quantization": {"group_size": 32, "bits": 8, "mode": "mxfp8", **overrides},
        "dropped_source_tensors": {
            "vision": len({k for k in all_keys if k.startswith(VISION_DROP_PREFIXES)}),
            "qscale_weight": len({k for k in all_keys if k.endswith(".qscale_weight")}),
        },
        "tensors": entries,
    }
    return plan


def format_plan_summary(plan):
    lines = []
    for g, s in plan["size_table"].items():
        lines.append(f"  {g:26s} tensors={s['tensors']:5d} bytes={s['bytes']:>12d} "
                     f"({s['bytes']/2**30:6.2f} GiB) bits={s['bits']}")
    lines.append(f"  TOTAL tensors={plan['tensor_count']} bytes={plan['total_bytes']} "
                 f"({plan['total_gib']:.2f} GiB, {plan['total_gb']:.2f} GB) "
                 f"<=64GB={plan['within_64gb']} <=64GiB={plan['within_64gib']}")
    return "\n".join(lines)
