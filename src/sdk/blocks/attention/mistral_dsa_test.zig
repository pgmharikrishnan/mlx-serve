//! Seeded projected-core oracle; independent scalar softmax and indexer ranking.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const Linear = @import("../../bases/blocks/linear.zig").Linear;
const dsa = @import("mistral_dsa.zig");
const testing = std.testing;

fn next(state: *u32) f32 {
    state.* = state.* *% 1664525 +% 1013904223;
    return @as(f32, @floatFromInt(state.* >> 8)) / 16777216.0 - 0.5;
}

fn fill(state: *u32, out: []f32) void {
    for (out) |*v| v.* = next(state);
}

/// Weight `[out, in]` from the oracle -> MLX's dense `Linear.w` `[in, out]`.
fn transposeWeight(a: std.mem.Allocator, src: []const f32, out_cols: usize, in_cols: usize) ![]f32 {
    const dst = try a.alloc(f32, src.len);
    for (0..out_cols) |o| for (0..in_cols) |i| {
        dst[i * out_cols + o] = src[o * in_cols + i];
    };
    return dst;
}

fn readOut(g: *ops.Graph, x: ops.Array) ![]const f32 {
    const flat = try g.contiguous(try g.astype(x, .float32));
    try mlx.check(mlx.mlx_array_eval(flat));
    const p = mlx.mlx_array_data_float32(flat) orelse return error.Unreadable;
    return p[0..@intCast(mlx.mlx_array_size(flat))];
}

fn check(keys: usize, topk: usize, numpy: [4]f32) !f32 {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const k = try a.alloc(f32, keys * 2);
    defer a.free(k);
    const v = try a.alloc(f32, keys * 2);
    defer a.free(v);
    const ik = try a.alloc(f32, keys);
    defer a.free(ik);
    var state: u32 = 2727;
    for (0..keys) |i| {
        k[2 * i] = next(&state);
        k[2 * i + 1] = next(&state);
        v[2 * i] = next(&state);
        v[2 * i + 1] = next(&state);
        ik[i] = @as(f32, @floatFromInt(i + 1)) / @as(f32, @floatFromInt(keys));
    }
    const q = [_]f32{ 0.3, -0.7, -0.5, 0.2 };
    // iq=1, weight=1: strictly increasing positive scores, no top-k ties.
    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const out = try dsa.attend(&g, try g.fromSlice(f32, &q, &.{ 1, 2, 1, 2 }), try g.fromSlice(f32, k, &.{ 1, 1, @intCast(keys), 2 }), try g.fromSlice(f32, v, &.{ 1, 1, @intCast(keys), 2 }), try g.fromSlice(f32, &.{1}, &.{ 1, 1, 1 }), try g.fromSlice(f32, ik, &.{ @intCast(keys), 1 }), try g.fromSlice(f32, &.{1}, &.{ 1, 1 }), @intCast(keys - 1), @intCast(topk));
    const actual = try readOut(&g, out);
    for (0..4) |i| try testing.expectApproxEqAbs(numpy[i], actual[i], 0.00001);
    const start = keys - @min(keys, topk);
    var max_diff: f32 = 0;
    for (0..2) |h| {
        var denom: f64 = 0;
        var sum = [_]f64{ 0, 0 };
        for (start..keys) |i| {
            const score: f64 = (@as(f64, q[2 * h]) * k[2 * i] + @as(f64, q[2 * h + 1]) * k[2 * i + 1]) / @sqrt(@as(f64, 2));
            const p = @exp(score);
            denom += p;
            sum[0] += p * v[2 * i];
            sum[1] += p * v[2 * i + 1];
        }
        for (0..2) |j| max_diff = @max(max_diff, @abs(actual[2 * h + j] - @as(f32, @floatCast(sum[j] / denom))));
    }
    return max_diff;
}

test "mistral dsa dense MQA at 17 keys matches numpy oracle" {
    const d = try check(17, 2048, .{ 0.02981820198, 0.05961088822, 0.013156807, 0.08107995013 });
    std.debug.print("[mistral-dsa] dense17 max|diff|={d:.6}\n", .{d});
    try testing.expect(d < 0.00001);
}

test "mistral dsa selects top 2048 keys at context 2051" {
    const d = try check(2051, 2048, .{ 0.008129456407, -0.002828765105, 0.007094963631, -0.001078191969 });
    std.debug.print("[mistral-dsa] top2048@2051 max|diff|={d:.6}\n", .{d});
    try testing.expect(d < 0.00001);
}

/// Full projected block (LayerNorm indexer, NoPE MQA, causal top-2, output projection),
/// all 213 seeded operands in `tests/mistral5_dsa_ref.py` order.
fn blockFixture() !f32 {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const hidden = 5;
    const heads = 2;
    const hd = 2;
    const iheads = 4;
    const idim = 4;
    const rows = 3;
    const topk = 2;
    var state: u32 = 2727;

    const x = try a.alloc(f32, rows * hidden);
    fill(&state, x);
    const wq_o = try a.alloc(f32, heads * hd * hidden);
    fill(&state, wq_o);
    const wk_o = try a.alloc(f32, hd * hidden);
    fill(&state, wk_o);
    const wv_o = try a.alloc(f32, hd * hidden);
    fill(&state, wv_o);
    const wo_o = try a.alloc(f32, hidden * heads * hd);
    fill(&state, wo_o);
    const wwq_o = try a.alloc(f32, iheads * idim * hidden);
    fill(&state, wwq_o);
    const wwk_o = try a.alloc(f32, idim * hidden);
    fill(&state, wwk_o);
    const ww_o = try a.alloc(f32, iheads * hidden);
    fill(&state, ww_o);
    const qn_w = try a.alloc(f32, hidden);
    fill(&state, qn_w);
    const qn_b = try a.alloc(f32, hidden);
    fill(&state, qn_b);
    const kn_w = try a.alloc(f32, idim);
    fill(&state, kn_w);
    const kn_b = try a.alloc(f32, idim);
    fill(&state, kn_b);

    const wq = try transposeWeight(a, wq_o, heads * hd, hidden);
    const wk = try transposeWeight(a, wk_o, hd, hidden);
    const wv = try transposeWeight(a, wv_o, hd, hidden);
    const wo = try transposeWeight(a, wo_o, hidden, heads * hd);
    const wwq = try transposeWeight(a, wwq_o, iheads * idim, hidden);
    const wwk = try transposeWeight(a, wwk_o, idim, hidden);
    const ww = try transposeWeight(a, ww_o, iheads, hidden);

    var g = ops.Graph.init(testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const w = dsa.Weights{
        .q = .{ .w = try g.fromSlice(f32, wq, &.{ hidden, heads * hd }) },
        .k = .{ .w = try g.fromSlice(f32, wk, &.{ hidden, hd }) },
        .v = .{ .w = try g.fromSlice(f32, wv, &.{ hidden, hd }) },
        .o = .{ .w = try g.fromSlice(f32, wo, &.{ heads * hd, hidden }) },
        .index_q = .{ .w = try g.fromSlice(f32, wwq, &.{ hidden, iheads * idim }) },
        .index_k = .{ .w = try g.fromSlice(f32, wwk, &.{ hidden, idim }) },
        .index_weights = .{ .w = try g.fromSlice(f32, ww, &.{ hidden, iheads }) },
        .q_norm_weight = try g.fromSlice(f32, qn_w, &.{hidden}),
        .q_norm_bias = try g.fromSlice(f32, qn_b, &.{hidden}),
        .k_norm_weight = try g.fromSlice(f32, kn_w, &.{idim}),
        .k_norm_bias = try g.fromSlice(f32, kn_b, &.{idim}),
        .heads = heads,
        .head_dim = hd,
        .index_heads = iheads,
        .index_dim = idim,
    };
    const p = try w.project(&g, try g.fromSlice(f32, x, &.{ rows, hidden }));
    try testing.expectEqualSlices(c_int, &.{ 1, heads, rows, hd }, ops.shape(p.q));
    try testing.expectEqualSlices(c_int, &.{ rows, hd }, ops.shape(p.k));
    try testing.expectEqualSlices(c_int, &.{ rows, hd }, ops.shape(p.v));
    try testing.expectEqualSlices(c_int, &.{ rows, iheads, idim }, ops.shape(p.index_q));
    try testing.expectEqualSlices(c_int, &.{ rows, idim }, ops.shape(p.index_k));
    try testing.expectEqualSlices(c_int, &.{ rows, iheads }, ops.shape(p.weights));
    const k4 = try g.reshape(p.k, &.{ 1, 1, rows, hd });
    const v4 = try g.reshape(p.v, &.{ 1, 1, rows, hd });
    const att = try dsa.attend(&g, p.q, k4, v4, p.index_q, p.index_k, p.weights, 0, topk);
    const out = try w.output(&g, att);
    try testing.expectEqualSlices(c_int, &.{ rows, hidden }, ops.shape(out));
    const actual = try readOut(&g, out);
    const want = [_]f32{
        -0.2882500939,  0.05499082679, 0.3011189261,  0.1577629859,  -0.1136529834,
        -0.0610083629,  0.09826378814, 0.1070237169,  0.03113202006, -0.0695590356,
        -0.04148964044, 0.09714135507, 0.09391599074, 0.02334391821, -0.06504224464,
    };
    var max_diff: f32 = 0;
    for (want, actual) |e, got| {
        const d = @abs(e - got);
        max_diff = @max(max_diff, d);
        try testing.expect(d < 0.00002);
    }
    return max_diff;
}

test "mistral dsa projected block matches numpy formula" {
    const d = try blockFixture();
    std.debug.print("[mistral-dsa] block max|diff|={d:.6}\n", .{d});
    try testing.expect(d < 0.00002);
}

/// Real DSA geometry (16 query heads, head_dim 256) at context 2048 compares against
/// scalar dense causal attention.
fn denseEquivalence() !f64 {
    if (mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const a = testing.allocator;
    const heads = 16;
    const hd = 256;
    const keys = 2048;
    const rows = 2;
    const offset = 2046;
    const iheads = 4;
    const idim = 128;
    var state: u32 = 2727;
    const q = try a.alloc(f32, heads * rows * hd);
    defer a.free(q);
    fill(&state, q);
    const k = try a.alloc(f32, keys * hd);
    defer a.free(k);
    fill(&state, k);
    const v = try a.alloc(f32, keys * hd);
    defer a.free(v);
    fill(&state, v);
    const iq = try a.alloc(f32, rows * iheads * idim);
    defer a.free(iq);
    fill(&state, iq);
    const ik = try a.alloc(f32, keys * idim);
    defer a.free(ik);
    fill(&state, ik);
    const w = try a.alloc(f32, rows * iheads);
    defer a.free(w);
    fill(&state, w);

    var g = ops.Graph.init(a, mlx.gpuStream());
    defer g.deinit();
    const qa = try g.fromSlice(f32, q, &.{ 1, heads, rows, hd });
    const ka = try g.fromSlice(f32, k, &.{ 1, 1, keys, hd });
    const va = try g.fromSlice(f32, v, &.{ 1, 1, keys, hd });
    const iqa = try g.fromSlice(f32, iq, &.{ rows, iheads, idim });
    const ika = try g.fromSlice(f32, ik, &.{ keys, idim });
    const wa = try g.fromSlice(f32, w, &.{ rows, iheads });
    const out = try dsa.attend(&g, qa, ka, va, iqa, ika, wa, offset, keys);
    const actual = try readOut(&g, out);
    try testing.expectEqualSlices(c_int, &.{ 1, heads, rows, hd }, ops.shape(out));

    const logits = try a.alloc(f64, keys);
    defer a.free(logits);
    var max_diff: f64 = 0;
    const scale: f64 = 1.0 / @sqrt(@as(f64, hd));
    for (0..rows) |r| {
        const pos = offset + r;
        for (0..heads) |h| {
            const qh = q[(h * rows + r) * hd ..][0..hd];
            var max_logit: f64 = -std.math.inf(f64);
            for (0..pos + 1) |j| {
                const kj = k[j * hd ..][0..hd];
                var dot: f64 = 0;
                for (0..hd) |d| dot += @as(f64, qh[d]) * @as(f64, kj[d]);
                const s = dot * scale;
                logits[j] = s;
                max_logit = @max(max_logit, s);
            }
            var denom: f64 = 0;
            for (0..pos + 1) |j| {
                const p = @exp(logits[j] - max_logit);
                logits[j] = p;
                denom += p;
            }
            for (0..hd) |d| {
                var sum: f64 = 0;
                for (0..pos + 1) |j| sum += logits[j] * @as(f64, v[j * hd + d]);
                const want = sum / denom;
                const got = @as(f64, actual[(h * rows + r) * hd + d]);
                max_diff = @max(max_diff, @abs(want - got));
            }
        }
    }
    return max_diff;
}

test "mistral dsa at 2048 context equals dense causal attention" {
    const d = try denseEquivalence();
    std.debug.print("[mistral-dsa] dense-equiv@2048 max|diff|={d:.6}\n", .{d});
    try testing.expect(d < 0.0001);
}
