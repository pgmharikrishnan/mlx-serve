#!/usr/bin/env python3
"""mistralai NemoChonk-Nano-95B-A7B-Preview (Mistral 5, model_type mistral5)
-> 4-bit MLX pack conforming to src/plugins/mistral5/AGENTS.md (contract 0ee5cabf).

--precision v1 (default): text-only, MTP and *.qscale_weight dropped; dense
linears affine 4-bit/group 64 (embed_tokens + lm_head affine 8-bit/group 64).
--precision hybrid (OWNBOARD-2735): mirrors the checkpoint precision mix:
FP8-with-qscale_weight linears (DSA wq/wk/wv/wo, indexer wq_b, shared_experts,
dense ffn, mtp_linear and MTP equivalents) -> MLX mxfp8 group 32; unquantized
BF16 dense tensors stay BF16; MTP head included under mtp.* (OWNBOARD-2733).
Routed experts keep their native MXFP4 bytes losslessly in both modes: source
U8 [out, in/2] viewed as little-endian U32 [out, in/8], stacked
[E, out, in/8] + U8 E8M0 scales [E, out, in/32] (MLX mxfp4, group 32). Sparse
source layers are renumbered to sequential fused blocks 0..43 per
hybrid_layer_pattern (non-E chars; trailing E fuses the MoE FFN). Streams one
layer at a time (peak RSS well under 24 GB). --plan writes a header-only JSON
plan (target dtype/bits, size table, fp8 error samples) without converting.

  python3 tests/convert_mistral5.py --src <download> --dst <new pack dir> [--precision hybrid]

Needs python3 with numpy + mlx (parallels tests/convert_mimo_v2.py). The
tokenizer sidecars are emitted by tests/convert_mistral5_tokenizer.py
(OWNBOARD-2725); pass --tokenizer-src to have this script invoke it.
"""

import argparse
import gc
import json
import os
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

from convert_mistral5_hybrid import (HEAD_DROP_PREFIXES, MTP_MXFP8, MTP_PLAIN, README_HYBRID, README_V1,
                                     VISION_DROP_PREFIXES, hybrid_quant_config, mxfp8_quant)
from convert_mistral5_hybrid_plan import build_plan, format_plan_summary

DTYPES = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U8": np.uint8, "U32": np.uint32}
DROP_PREFIXES = HEAD_DROP_PREFIXES
SRC_LAYER_KEYS = {
    "attention_norm.weight",
    "attention_connection.reader.read_logit",
    "attention_connection.writer.write_logit",
    "attention_connection.writer.discount.retention_logit",
    "ffn_norm.weight",
    "ffn_connection.reader.read_logit",
    "ffn_connection.writer.write_logit",
    "ffn_connection.writer.discount.retention_logit",
}


class Source:
    """Pread tensor reader over the consolidated index: no mmap, no shard resident."""

    def __init__(self, root: Path):
        self.root = root
        index = json.loads((root / "consolidated.safetensors.index.json").read_text())
        self.where = index["weight_map"]
        self.fds = {}
        self.headers = {}
        self.used = set()

    def _handle(self, name):
        fname = self.where[name]
        if fname not in self.fds:
            fd = os.open(self.root / fname, os.O_RDONLY)
            n = struct.unpack("<Q", os.pread(fd, 8, 0))[0]
            hdr = json.loads(os.pread(fd, n, 8))
            hdr.pop("__metadata__", None)
            self.fds[fname] = fd
            self.headers[fname] = (hdr, 8 + n)
        return self.fds[fname], self.headers[fname]

    def raw(self, name):
        self.used.add(name)
        fd, (hdr, base) = self._handle(name)
        h = hdr[name]
        if h["dtype"] not in DTYPES:
            raise ValueError(f"{name}: unsupported source dtype {h['dtype']}")
        a, b = h["data_offsets"]
        data = os.pread(fd, b - a, base + a)
        arr = np.frombuffer(data, dtype=DTYPES[h["dtype"]]).reshape(h["shape"])
        return h["dtype"], arr

    def header(self, name):
        _, (hdr, _) = self._handle(name)
        return hdr[name]

    def mx(self, name):
        dt, arr = self.raw(name)
        if dt == "BF16":
            return mx.array(arr).view(mx.bfloat16)
        if dt == "F32":
            return mx.array(arr, dtype=mx.float32)
        if dt == "U8":
            return mx.array(arr, dtype=mx.uint8)
        raise ValueError(f"{name}: unsupported pass-through dtype {dt}")


def blocks_of(pattern: str):
    """44 fused blocks: every non-E pattern char is a block in source layer order;
    a following E fuses the MoE FFN into that mixer block."""
    out = []
    for i, c in enumerate(pattern):
        if c == "E":
            continue
        fused = i + 1 < len(pattern) and pattern[i + 1] == "E"
        kind = {"-": "mlp", "M": "shortcut_moe_gdp" if fused else "linear_attention",
                "*": "shortcut_moe_attn" if fused else "full_attention"}[c]
        out.append((i, c, fused, kind))
    assert len(out) == 44 and sum(1 for b in out if b[2]) == 28, len(out)
    return out


def put_affine(out, name, w, bits, group_size=64):
    q, s, b = mx.quantize(w.astype(mx.bfloat16), group_size=group_size, bits=bits)
    mx.eval(q, s, b)
    out[name + ".weight"], out[name + ".scales"], out[name + ".biases"] = q, s, b


def put_dense(out, name, src, src_key, bits=4):
    put_affine(out, name, src.mx(src_key), bits)


def copy_plain(src, out, dst_name, src_name):
    out[dst_name] = src.mx(src_name)


def put_mxfp8(out, name, src, key):
    """BF16 weight + F32 qscale_weight -> MLX mxfp8 U32 [rows, in/4] + U8 [rows, in/32]."""
    dt, wu = src.raw(key + ".weight")
    dq, qs = src.raw(key + ".qscale_weight")
    if dt != "BF16" or dq != "F32":
        raise ValueError(f"{key}: mxfp8 source dtypes {dt}/{dq}")
    packed, scales = mxfp8_quant(wu, qs)
    out[name + ".weight"] = mx.array(packed)
    out[name + ".scales"] = mx.array(scales)


def stack_experts(src, pre, part):
    """[512] per-expert U8 weights -> one [E, out, in/8] U32 bank; E8M0 scales U8 [E, out, in/32]."""
    ws, ss = [], []
    for e in range(512):
        dt, w = src.raw(f"{pre}experts.{e}.{part}.weight")
        assert dt == "U8" and w.shape[-1] % 4 == 0, (e, part, dt, w.shape)
        ws.append(w.view(np.uint32))
        dts, s = src.raw(f"{pre}experts.{e}.{part}.weight_scale")
        assert dts == "U8", (e, part, dts)
        ss.append(s)
    wbank = mx.array(np.stack(ws))
    sbank = mx.array(np.stack(ss))
    mx.eval(wbank, sbank)
    return wbank, sbank


def convert_block(src, blk, src_layer, c, fused, out, precision="v1"):
    sp, op = f"layers.{src_layer}.", f"model.layers.{blk}."
    if c in ("M", "*"):
        copy_plain(src, out, op + "input_layernorm.weight", sp + "attention_norm.weight")
        for suf in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            copy_plain(src, out, op + "attention_connection." + suf, sp + "attention_connection." + suf)
        a = sp + "attention."
        if c == "M":
            for srcn, dst in (("wq", "q_proj"), ("wk", "k_proj"), ("wv", "v_proj"), ("wo", "o_proj"),
                              ("wo_gate", "z_proj"), ("w_beta", "beta_proj"), ("w_decay", "decay_proj")):
                if precision == "hybrid":
                    copy_plain(src, out, op + "self_attn." + dst + ".weight", a + srcn + ".weight")
                else:
                    put_dense(out, op + "self_attn." + dst, src, a + srcn + ".weight")
            for n in ("q_conv1d", "k_conv1d", "v_conv1d", "o_norm"):
                copy_plain(src, out, op + "self_attn." + n + ".weight", a + n + ".weight")
            copy_plain(src, out, op + "self_attn.decay.A_log", a + "decay.A_log")
            copy_plain(src, out, op + "self_attn.decay.dt_bias", a + "decay.dt_bias")
        else:
            for srcn, dst in (("wq", "q_proj"), ("wk", "k_proj"), ("wv", "v_proj"), ("wo", "o_proj")):
                if precision == "hybrid":
                    put_mxfp8(out, op + "self_attn." + dst, src, a + srcn)
                else:
                    put_dense(out, op + "self_attn." + dst, src, a + srcn + ".weight")
            idx = op + "self_attn.indexer."
            si = a + "indexer."
            for n in ("q_input_norm.weight", "q_input_norm.bias", "k_norm.weight", "k_norm.bias"):
                copy_plain(src, out, idx + n, si + n)
            if precision == "hybrid":
                put_mxfp8(out, idx + "wq_b", src, si + "wq_b")
                copy_plain(src, out, idx + "wk.weight", si + "wk.weight")
                copy_plain(src, out, idx + "weights_proj.weight", si + "weights_proj.weight")
            else:
                put_dense(out, idx + "wq_b", src, si + "wq_b.weight")
                put_dense(out, idx + "wk", src, si + "wk.weight")
                put_dense(out, idx + "weights_proj", src, si + "weights_proj.weight")
    if fused or c == "-":
        copy_plain(src, out, op + "post_attention_layernorm.weight", sp + "ffn_norm.weight")
        for suf in ("reader.read_logit", "writer.write_logit", "writer.discount.retention_logit"):
            copy_plain(src, out, op + "ffn_connection." + suf, sp + "ffn_connection." + suf)
    if fused:
        copy_plain(src, out, op + "shortcut_moe_pre_norm.weight", sp + "shortcut_moe_pre_norm.weight")
        copy_plain(src, out, op + "shortcut_moe_reader.read_logit", sp + "shortcut_moe_reader.read_logit")
        copy_plain(src, out, op + "router_biases", sp + "router_biases")
        copy_plain(src, out, op + "moe.gate.weight", sp + "gate.weight")
        if precision == "hybrid":
            copy_plain(src, out, op + "moe.routed_down_proj.weight", sp + "routed_expert_down_proj.weight")
            copy_plain(src, out, op + "moe.routed_up_proj.weight", sp + "routed_expert_up_proj.weight")
        else:
            put_dense(out, op + "moe.routed_down_proj", src, sp + "routed_expert_down_proj.weight")
            put_dense(out, op + "moe.routed_up_proj", src, sp + "routed_expert_up_proj.weight")
        copy_plain(src, out, op + "moe.routed_norm.weight", sp + "routed_expert_norm.weight")
        for part in ("w1", "w2"):
            if precision == "hybrid":
                put_mxfp8(out, op + f"moe.shared_experts.{part}", src, sp + f"shared_experts.{part}")
            else:
                put_dense(out, op + f"moe.shared_experts.{part}", src, sp + f"shared_experts.{part}.weight")
        for part in ("w1", "w2"):
            w, s = stack_experts(src, sp, part)
            out[op + f"moe.experts.{part}.weight"] = w
            out[op + f"moe.experts.{part}.scales"] = s
    elif c == "-":
        if precision == "hybrid":
            put_mxfp8(out, op + "mlp.up_proj", src, sp + "ffn.ffn.w1")
            put_mxfp8(out, op + "mlp.down_proj", src, sp + "ffn.ffn.w2")
        else:
            put_dense(out, op + "mlp.up_proj", src, sp + "ffn.ffn.w1.weight")
            put_dense(out, op + "mlp.down_proj", src, sp + "ffn.ffn.w2.weight")


def convert_mtp(src, out):
    """MTP head (OWNBOARD-2733 mtp.* names): dense linears follow the hybrid map."""
    for s, d in MTP_PLAIN.items():
        copy_plain(src, out, d, s)
    for s, d in MTP_MXFP8.items():
        put_mxfp8(out, d, src, s[:-7])
    for part in ("w1", "w2"):
        w, s = stack_experts(src, "mtp_layers.0.", part)
        out[f"mtp.layers.0.moe.experts.{part}.weight"] = w
        out[f"mtp.layers.0.moe.experts.{part}.scales"] = s


def pack_config(params, blocks, precision="v1"):
    cfg = {}
    skip = {"dim", "n_layers", "hidden_dim", "n_heads", "n_kv_heads", "norm_eps", "tied_embeddings",
            "vision_encoder", "quantization"}
    if precision == "v1":
        skip.add("mtp")
    for k, v in params.items():
        if k not in skip:
            cfg[k] = v
    cfg.update({
        "model_type": "mistral5",
        "architectures": ["NemoChonkForCausalLM"],
        "vocab_size": params["vocab_size"],
        "hidden_size": params["dim"],
        "intermediate_size": params["hidden_dim"],
        "num_attention_heads": params["n_heads"],
        "num_key_value_heads": params["n_kv_heads"],
        "head_dim": params["head_dim"],
        "rms_norm_eps": params["norm_eps"],
        "rope_theta": params["rope_theta"],
        "max_position_embeddings": params["max_position_embeddings"],
        "tie_word_embeddings": params["tied_embeddings"],
        "bos_token_id": 1,
        "eos_token_id": [2],
        "num_hidden_layers": len(blocks),
        "layer_types": [b[3] for b in blocks],
    })
    if precision == "hybrid":
        cfg["quantization"] = hybrid_quant_config(blocks)
        return cfg
    q = {"group_size": 64, "bits": 4, "mode": "affine"}
    q["model.embed_tokens"] = {"group_size": 64, "bits": 8, "mode": "affine"}
    q["lm_head"] = {"group_size": 64, "bits": 8, "mode": "affine"}
    for blk, _c, fused, _kind in blocks:
        if fused:
            for part in ("w1", "w2"):
                q[f"model.layers.{blk}.moe.experts.{part}"] = {"group_size": 32, "bits": 4, "mode": "mxfp4"}
    cfg["quantization"] = q
    return cfg


class Writer:
    def __init__(self, dst: Path):
        self.dst, self.weight_map, self.total = dst, {}, 0

    def save(self, fname, tensors):
        mx.eval(tensors)
        mx.save_safetensors(str(self.dst / fname), tensors, metadata={"format": "mlx"})
        for k, v in tensors.items():
            self.weight_map[k] = fname
            self.total += v.nbytes

    def finish(self):
        index = {"metadata": {"total_size": self.total}, "weight_map": dict(sorted(self.weight_map.items()))}
        (self.dst / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, type=Path)
    ap.add_argument("--dst", type=Path)
    ap.add_argument("--precision", choices=("v1", "hybrid"), default="v1")
    ap.add_argument("--plan", type=Path, help="write header-only hybrid plan JSON and exit")
    ap.add_argument("--tokenizer-src", type=Path, help="dir holding tekken.json; runs tests/convert_mistral5_tokenizer.py into dst")
    ap.add_argument("--tokenizer-from", type=Path, help="copy tokenizer.json, tokenizer_config.json and LICENSE.md from an existing pack")
    ap.add_argument("--fsync", action="store_true", help="fsync shards before finishing")
    args = ap.parse_args()
    mx.set_default_device(mx.cpu)
    params = json.loads((args.src / "params.json").read_text())
    src = Source(args.src)
    blocks = blocks_of(params["hybrid_layer_pattern"])
    if args.plan:
        plan = build_plan(src, params, blocks)
        args.plan.parent.mkdir(parents=True, exist_ok=True)
        args.plan.write_text(json.dumps(plan, indent=2) + "\n")
        print(format_plan_summary(plan), flush=True)
        return 0
    if not args.dst:
        raise SystemExit("--dst is required")
    if args.dst.exists():
        raise SystemExit(f"refusing existing dst: {args.dst}")
    partial = args.dst.with_name(args.dst.name + f".partial-{os.getpid()}")
    partial.mkdir(parents=True)
    writer = Writer(partial)
    t0 = time.time()

    head = {}
    if args.precision == "hybrid":
        copy_plain(src, head, "model.embed_tokens.weight", "tok_embeddings.weight")
        copy_plain(src, head, "lm_head.weight", "output.weight")
    else:
        put_affine(head, "model.embed_tokens", src.mx("tok_embeddings.weight"), 8)
        put_affine(head, "lm_head", src.mx("output.weight"), 8)
    copy_plain(src, head, "model.norm.weight", "norm.weight")
    copy_plain(src, head, "model.wide_residual_readout.read_logit", "wide_residual_readout.read_logit")
    writer.save("model-head.safetensors", head)
    del head
    print(f"[{time.time() - t0:7.1f}s] head: {len(writer.weight_map)} tensors, {writer.total / 2**30:.2f} GiB", flush=True)

    for blk, (src_layer, c, fused, kind) in enumerate(blocks):
        out = {}
        convert_block(src, blk, src_layer, c, fused, out, args.precision)
        writer.save(f"model-layer{blk:02d}.safetensors", out)
        del out
        gc.collect()
        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        print(f"[{time.time() - t0:7.1f}s] block {blk:02d} src.layers.{src_layer} {kind}: "
              f"{len(writer.weight_map)} tensors, {writer.total / 2**30:.2f} GiB", flush=True)

    if args.precision == "hybrid":
        out = {}
        convert_mtp(src, out)
        writer.save("model-mtp.safetensors", out)
        del out
        print(f"[{time.time() - t0:7.1f}s] mtp: {len(writer.weight_map)} tensors, {writer.total / 2**30:.2f} GiB", flush=True)

    all_keys = set(src.where)
    drop_prefixes = VISION_DROP_PREFIXES if args.precision == "hybrid" else DROP_PREFIXES
    drop_qscale = not (args.precision == "hybrid")
    classified_drop = {k for k in all_keys
                       if k.startswith(drop_prefixes) or (drop_qscale and k.endswith(".qscale_weight"))}
    missing = all_keys - src.used - classified_drop
    overlap = src.used & classified_drop
    if missing or overlap:
        raise SystemExit(f"source coverage failed: missing={sorted(missing)[:10]} overlap={sorted(overlap)[:10]}")
    dropped = len(classified_drop)
    if args.fsync:
        for p in partial.glob("*.safetensors"):
            fd = os.open(p, os.O_RDONLY)
            os.fsync(fd)
            os.close(fd)
    writer.finish()
    (partial / "config.json").write_text(json.dumps(pack_config(params, blocks, args.precision), indent=2) + "\n")
    (partial / "README.md").write_text(README_HYBRID if args.precision == "hybrid" else README_V1)
    shutil.copy2(args.src / "LICENSE.md", partial / "LICENSE.md")
    if args.tokenizer_from:
        for fn in ("tokenizer.json", "tokenizer_config.json", "LICENSE.md", "generation_config.json"):
            if (args.tokenizer_from / fn).exists():
                shutil.copy2(args.tokenizer_from / fn, partial / fn)
            elif fn in ("tokenizer.json", "tokenizer_config.json", "LICENSE.md"):
                raise SystemExit(f"missing {fn} in --tokenizer-from {args.tokenizer_from}")
    if args.tokenizer_src:
        tok_script = Path(__file__).resolve().parent / "convert_mistral5_tokenizer.py"
        if not tok_script.exists():
            raise SystemExit(f"tokenizer script missing: {tok_script}")
        subprocess.run([sys.executable, str(tok_script), "--tekken", str(args.tokenizer_src / "tekken.json"),
                        "--out", str(partial)], check=True)
    os.replace(partial, args.dst)
    print(f"done in {time.time() - t0:.0f}s: {len(writer.weight_map)} tensors, {writer.total / 2**30:.2f} GiB "
          f"({writer.total} bytes), dropped {dropped} source tensors -> {args.dst}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
