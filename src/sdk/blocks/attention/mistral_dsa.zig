//! Mistral 5's NoPE sparse MQA core. Projections and cache storage belong to the caller.
//! Reference: Mistral5-NemoChonk-Preview 16916ca8, mistral_large5/nvidia/indexer.py
//! and tests/kernels/attention/test_fused_mqa_topk.py. FP8 cache emulation is not used.
const std = @import("std");
const ops = @import("../../../mlx/ops.zig");
const Graph = ops.Graph;
const Array = ops.Array;

const Linear = @import("../../bases/blocks/linear.zig").Linear;

/// Projection output; the caller appends `k`, `v` `[rows, head_dim]` and `index_k` `[rows, index_dim]`
/// to their separate contiguous cache rows, then attends over cache views (`attend` below).
/// `q` is `[1, heads, rows, head_dim]`, `index_q` `[rows, index_heads, index_dim]` and `weights`
/// `[rows, index_heads]`.
pub const Projected = struct { q: Array, k: Array, v: Array, index_q: Array, index_k: Array, weights: Array };
pub const Weights = struct {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    index_q: Linear,
    index_k: Linear,
    index_weights: Linear,
    q_norm_weight: Array,
    q_norm_bias: Array,
    k_norm_weight: Array,
    k_norm_bias: Array,
    heads: c_int,
    head_dim: c_int,
    index_heads: c_int,
    index_dim: c_int,

    /// x [rows, hidden]. No rotary embedding; norm epsilon is the checkpoint's 1e-6.
    pub fn project(w: *const Weights, g: *Graph, x: Array) !Projected {
        const sh = ops.shape(x);
        if (sh.len != 2 or sh[0] < 1 or w.heads < 1 or w.head_dim < 1 or w.index_heads < 1 or w.index_dim < 1) return error.InvalidShape;
        const rows = sh[0];
        const q = try g.transpose(try g.reshape(try w.q.forward(g, x), &.{ rows, w.heads, w.head_dim }), &.{ 1, 0, 2 });
        const iq_in = try g.layerNorm(x, w.q_norm_weight, w.q_norm_bias, 1e-6);
        const iq = try g.reshape(try w.index_q.forward(g, iq_in), &.{ rows, w.index_heads, w.index_dim });
        const ik = try g.layerNorm(try w.index_k.forward(g, x), w.k_norm_weight, w.k_norm_bias, 1e-6);
        const factor: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(w.index_heads)) * @as(f32, @floatFromInt(w.index_dim)));
        return .{ .q = try g.expandDims(q, 0), .k = try w.k.forward(g, x), .v = try w.v.forward(g, x), .index_q = iq, .index_k = ik, .weights = try g.mulScalar(try w.index_weights.forward(g, x), factor) };
    }

    /// Project [1,heads,rows,head_dim] attention output back to [rows,hidden].
    pub fn output(w: *const Weights, g: *Graph, attended: Array) !Array {
        const sh = ops.shape(attended);
        if (sh.len != 4 or sh[0] != 1 or sh[1] != w.heads or sh[3] != w.head_dim) return error.InvalidShape;
        const merged = try g.reshape(try g.transpose(attended, &.{ 0, 2, 1, 3 }), &.{ sh[2], w.heads * w.head_dim });
        return w.o.forward(g, merged);
    }
};

/// q [1,H,Q,D], k/v [1,1,K,D], iq [Q,I,J], ik [K,J], w [Q,I].
/// Cache contains separate K, V, and index-key rows; q starts at absolute position `offset`.
/// The caller appends this chunk's rows before calling. Returns [1,H,Q,D].
/// The score sheet is O(Q*K); callers must account for this transient and chunk prefill.
pub fn attend(g: *Graph, q: Array, k: Array, v: Array, iq: Array, ik: Array, w: Array, offset: c_int, topk: c_int) !Array {
    var c = g.scope();
    defer c.deinit();
    const qs = ops.shape(q);
    const ks = ops.shape(k);
    const vs = ops.shape(v);
    const is = ops.shape(iq);
    const js = ops.shape(ik);
    const ws = ops.shape(w);
    if (qs.len != 4 or ks.len != 4 or vs.len != 4 or is.len != 3 or js.len != 2 or ws.len != 2) return error.InvalidShape;
    const rows = qs[2];
    const keys = ks[2];
    if (qs[0] != 1 or ks[0] != 1 or ks[1] != 1 or vs[0] != 1 or vs[1] != 1 or vs[2] != keys or vs[3] != ks[3] or qs[3] != ks[3] or rows < 1 or keys < 1 or offset < 0 or offset + rows > keys or topk < 1 or is[0] != rows or is[1] < 1 or is[2] < 1 or js[0] != keys or js[1] != is[2] or ws[0] != rows or ws[1] != is[1]) return error.InvalidShape;
    const posq = try c.expandDims(try c.arange(offset, offset + rows, 1, .int32), 1);
    const posk = try c.expandDims(try c.arange(0, keys, 1, .int32), 0);
    const causal = try c.less(posk, try c.addScalar(posq, 1));
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(qs[3])));
    if (keys <= topk) {
        const mask = try c.expandDims(try c.expandDims(causal, 0), 0);
        return g.keep(try c.sdpa(q, k, v, scale, .{ .array = mask }));
    }
    const idxq = try c.transpose(try c.astype(iq, .float32), &.{ 1, 0, 2 });
    const idxk = try c.transpose(try c.astype(ik, .float32), &.{ 1, 0 });
    const dots = try c.matmul(idxq, idxk);
    const relu = try c.maximum(dots, try c.scalar(0, .float32));
    const weights = try c.expandDims(try c.transpose(try c.astype(w, .float32), &.{ 1, 0 }), 2);
    const scores = try c.sum(try c.mul(relu, weights), 0, false);
    const masked = try c.where(causal, scores, try c.scalar(-std.math.inf(f32), .float32));
    const partition = try c.argpartition(masked, keys - topk, -1);
    const picks = try c.sliceAxis(partition, 1, keys - topk, keys);
    const chosen_causal = try c.less(picks, try c.addScalar(posq, 1));
    const indices = try c.broadcast(try c.expandDims(picks, 2), &.{ rows, topk, qs[3] });
    const key_rows = try c.broadcast(try c.reshape(k, &.{ 1, keys, qs[3] }), &.{ rows, keys, qs[3] });
    const val_rows = try c.broadcast(try c.reshape(v, &.{ 1, keys, qs[3] }), &.{ rows, keys, qs[3] });
    const selected_k = try c.expandDims(try c.takeAlong(key_rows, indices, 1), 1);
    const selected_v = try c.expandDims(try c.takeAlong(val_rows, indices, 1), 1);
    const q_rows = try c.expandDims(try c.transpose(try c.reshape(q, &.{ qs[1], rows, qs[3] }), &.{ 1, 0, 2 }), 2);
    const mask = try c.expandDims(try c.expandDims(chosen_causal, 1), 1);
    const out = try c.sdpa(q_rows, selected_k, selected_v, scale, .{ .array = mask });
    return g.keep(try c.expandDims(try c.transpose(try c.reshape(out, &.{ rows, qs[1], qs[3] }), &.{ 1, 0, 2 }), 0));
}
