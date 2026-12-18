//! Gated DeltaProduct: each token becomes consecutive GDN updates. Equations and
//! head-major checkpoint layout follow Mistral mistral_large5/nvidia/gdp.py.
const std = @import("std");
const mlx = @import("../../../mlx/ffi.zig");
const ops = @import("../../../mlx/ops.zig");
const conv1d = @import("../../bases/blocks/conv1d.zig");
const kernels = @import("kernels.zig");
const gate = @import("gate.zig");
const Graph = ops.Graph;
const Array = ops.Array;

pub const Geometry = struct { hk: c_int, hv: c_int, dk: c_int, dv: c_int, steps: c_int, kernel: c_int, eps: f32 };
pub const Inputs = struct {
    q: Array,
    k: Array,
    v: Array,
    beta: Array,
    decay: Array,
    z: Array,
    conv_weight: Array,
    a_log: Array,
    dt_bias: Array,
    norm_weight: Array,
    conv_state: ?Array = null,
    state: ?Array = null,
};
pub const Output = struct { y: Array, conv_state: Array, state: Array };

fn l2(g: *Graph, x: Array) !Array {
    const f = try g.astype(x, .float32);
    return g.mul(f, try g.rsqrt(try g.addScalar(try g.sum(try g.square(f), -1, true), 1e-6)));
}

/// Projected q/k/v, gates and depthwise weights in checkpoint order. Returns the
/// gate- and RMS-normalized per-head output before o_proj and both caches, owned
/// by the Graph. A prefill chunk (blocked kernel when eligible) and a single
/// token use the same scan and cache handoff.
pub fn run(g: *Graph, geo: Geometry, x: Inputs) !Output {
    if (geo.hk <= 0 or geo.hv <= 0 or geo.dk <= 0 or geo.dv <= 0 or geo.steps <= 0 or geo.kernel <= 1 or @mod(geo.hv, geo.hk) != 0 or @mod(geo.dk, 32) != 0) return error.UnsupportedGdpGeometry;
    const sh = ops.shape(x.q);
    if (sh.len != 3 or sh[0] <= 0 or sh[1] <= 0 or sh[2] != geo.hk * geo.dk) return error.InvalidGdpShape;
    const b = sh[0];
    const t = sh[1];
    const qd = geo.hk * geo.dk;
    const kd = qd * geo.steps;
    const vd = geo.hv * geo.dv * geo.steps;
    const cd = qd + kd + vd;
    const mixed = try g.concat(&.{ x.q, x.k, x.v }, 2);
    const cv = try conv1d.run(g, mixed, x.conv_state, x.conv_weight, null, b, cd, geo.kernel, true);
    const q = try l2(g, try g.reshape(try g.sliceAxis(cv.y, 2, 0, qd), &.{ b, t, geo.hk, geo.dk }));
    const k = try l2(g, try g.reshape(try g.sliceAxis(cv.y, 2, qd, qd + kd), &.{ b, t, geo.hk, geo.steps, geo.dk }));
    const v = try g.astype(try g.reshape(try g.sliceAxis(cv.y, 2, qd + kd, cd), &.{ b, t, geo.hv, geo.steps, geo.dv }), .float32);
    const qs = try g.mulScalar(q, 1.0 / @sqrt(@as(f32, @floatFromInt(geo.dk))));
    const q_exp = try g.repeat(try g.expandDims(qs, 2), geo.steps, 2);
    const q_flat = try g.reshape(q_exp, &.{ b, t * geo.steps, geo.hk, geo.dk });
    const k_flat = try g.reshape(try g.transpose(k, &.{ 0, 1, 3, 2, 4 }), &.{ b, t * geo.steps, geo.hk, geo.dk });
    const v_flat = try g.reshape(try g.transpose(v, &.{ 0, 1, 3, 2, 4 }), &.{ b, t * geo.steps, geo.hv, geo.dv });
    const beta = try g.sigmoid(try g.astype(try g.reshape(x.beta, &.{ b, t, geo.hv, geo.steps }), .float32));
    const beta_flat = try g.reshape(try g.transpose(beta, &.{ 0, 1, 3, 2 }), &.{ b, t * geo.steps, geo.hv });
    const alpha = try g.adopt(try gate.gdnGateChain(x.a_log, x.decay, x.dt_bias, .float32, g.s));
    const first = try g.expandDims(alpha, 2);
    const rest = try g.ones(&.{ b, t, geo.steps - 1, geo.hv }, .float32);
    const gates = try g.reshape(try g.concat(&.{ first, rest }, 2), &.{ b, t * geo.steps, geo.hv });
    const state = x.state orelse try g.zeros(&.{ b, geo.hv, geo.dv, geo.dk }, .float32);
    if (!mlx.streamIsGpu(g.s)) return error.GdpGpuRequired;
    const updates = t * geo.steps;
    const blocked = kernels.gdnBlockedEnabled() and kernels.gdnBlockedEligible(updates, geo.dk, geo.dv, geo.hk, geo.hv);
    const route: kernels.GdnRoute = if (blocked) .blocked else .stock;
    const tb: u32 = if (blocked) kernels.GDN_BLOCK_T else 16;
    const rec = try kernels.gdnRunYState(route, tb, q_flat, k_flat, v_flat, gates, beta_flat, state, b, updates, geo.hk, geo.hv, geo.dk, geo.dv, g.s);
    const scan = try g.adopt(rec.y);
    const next = try g.adopt(rec.state);
    const rows = try g.reshape(scan, &.{ b, t, geo.steps, geo.hv, geo.dv });
    const y = try g.reshape(try g.sliceAxis(rows, 2, geo.steps - 1, geo.steps), &.{ b, t, geo.hv, geo.dv });
    const z = try g.reshape(x.z, &.{ b, t, geo.hv, geo.dv });
    const gated = try g.mul(try g.astype(y, .float32), try g.silu(try g.astype(z, .float32)));
    const inv = try g.rsqrt(try g.addScalar(try g.mean(try g.square(gated), -1, true), geo.eps));
    const normed = try g.mul(try g.mul(gated, inv), try g.reshape(x.norm_weight, &.{ 1, 1, geo.hv, geo.dv }));
    return .{ .y = try g.reshape(normed, &.{ b, t, geo.hv * geo.dv }), .conv_state = cv.window, .state = next };
}

fn fixture(g: *Graph, shape: []const c_int, seed: usize) !Array {
    var n: usize = 1;
    for (shape) |d| n *= @intCast(d);
    const vals = try std.testing.allocator.alloc(f32, n);
    defer std.testing.allocator.free(vals);
    for (vals, 0..) |*v, i| {
        const num: i32 = @as(i32, @intCast((i * 37 + seed * 13) % 101)) - 50;
        v.* = @as(f32, @floatFromInt(num)) / 100.0;
    }
    return g.fromSlice(f32, vals, shape);
}

test "GDP projected block matches numpy and chunked prefill matches decode" {
    if (!mlx.metalKernelsAvailable() or mlx.noGpuBackend() or mlx.virtualGpu()) return error.SkipZigTest;
    const parity = @import("../../testing/parity.zig");
    var g = Graph.init(std.testing.allocator, mlx.gpuStream());
    defer g.deinit();
    const geo = Geometry{ .hk = 2, .hv = 2, .dk = 32, .dv = 2, .steps = 3, .kernel = 2, .eps = 1e-5 };
    const x = Inputs{
        .q = try fixture(&g, &.{ 1, 3, 64 }, 1),
        .k = try fixture(&g, &.{ 1, 3, 192 }, 2),
        .v = try fixture(&g, &.{ 1, 3, 12 }, 3),
        .conv_weight = try fixture(&g, &.{ 268, 2, 1 }, 4),
        .decay = try fixture(&g, &.{ 1, 3, 2 }, 5),
        .beta = try fixture(&g, &.{ 1, 3, 6 }, 6),
        .z = try fixture(&g, &.{ 1, 3, 4 }, 7),
        .a_log = try fixture(&g, &.{2}, 8),
        .dt_bias = try fixture(&g, &.{2}, 9),
        .norm_weight = try fixture(&g, &.{4}, 10),
    };
    const all = try run(&g, geo, x);
    const got = try parity.hostF32(try g.contiguous(all.y));
    const want = [_]f32{ 0.0400904122, 0.000566389061, -0.0116786507, 0.00687889259, 0.00756174465, 0.0379812021, -0.0161210715, -0.0015687089, 0.0306269934, 0.0302938343, -0.0000647209089, -0.0109155082 };
    for (got, want) |a, b| try std.testing.expectApproxEqAbs(b, a, 0.0002);
    const state_got = try parity.hostF32(try g.contiguous(all.state));
    const state_want = [_]f32{ -0.00028200564, -0.0162314624, 0.0212024935, 0.00641990174, 0.0104560526, 0.00778663252, -0.0138045475, 0.0191309936 };
    for (state_want, 0..) |b, i| try std.testing.expectApproxEqAbs(b, state_got[i], 0.0001);
    var previous_conv: ?Array = null;
    var previous_state: ?Array = null;
    var ys: [3]Array = undefined;
    for (0..3) |i| {
        const n: c_int = @intCast(i);
        const y = try run(&g, geo, .{
            .q = try g.sliceAxis(x.q, 1, n, n + 1),
            .k = try g.sliceAxis(x.k, 1, n, n + 1),
            .v = try g.sliceAxis(x.v, 1, n, n + 1),
            .beta = try g.sliceAxis(x.beta, 1, n, n + 1),
            .decay = try g.sliceAxis(x.decay, 1, n, n + 1),
            .z = try g.sliceAxis(x.z, 1, n, n + 1),
            .conv_weight = x.conv_weight,
            .a_log = x.a_log,
            .dt_bias = x.dt_bias,
            .norm_weight = x.norm_weight,
            .conv_state = previous_conv,
            .state = previous_state,
        });
        ys[i] = y.y;
        previous_conv = y.conv_state;
        previous_state = y.state;
    }
    try std.testing.expect((try parity.maxAbsDiffF32(all.y, try g.concat(&ys, 1), g.s)) < 1e-6);
    try std.testing.expect((try parity.maxAbsDiffF32(all.state, previous_state.?, g.s)) < 1e-6);
    try std.testing.expect((try parity.maxAbsDiffF32(all.conv_state, previous_conv.?, g.s)) < 1e-6);
}
