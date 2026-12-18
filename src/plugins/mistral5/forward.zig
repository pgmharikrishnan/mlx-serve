//! Forward graph for mistral5: wide-residual trunk, GDP, DSA, dense relu2 and latent shortcut MoE.
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const config = @import("config.zig");
const mdl = @import("model.zig");
const gdp_mod = @import("../../sdk/blocks/gdn/gdp.zig");
const conv1d = @import("../../sdk/bases/blocks/conv1d.zig");
const embed_blk = @import("../../sdk/bases/blocks/embed.zig");
const dsa_blk = @import("../../sdk/blocks/attention/mistral_dsa.zig");
const experts_mod = @import("../../sdk/blocks/moe/experts.zig");

const Graph = ops.Graph;
const Array = ops.Array;
const Dtype = mlx.mlx_dtype;
const gpa = std.heap.c_allocator;
const Verdict = abi.Verdict;

fn ab(x: Array) abi.Array {
    return .{ .ctx = x.ctx };
}
fn mx(x: abi.Array) Array {
    return .{ .ctx = x.ctx };
}

pub fn rmsF32(g: *Graph, x: Array, w: Array, eps: f32, dt: Dtype) !Array {
    const xf = try g.astype(x, .float32);
    const inv = try g.rsqrt(try g.addScalar(try g.mean(try g.square(xf), -1, true), eps));
    var y = try g.mul(try g.mul(xf, inv), try g.astype(w, .float32));
    if (dt != .float32) y = try g.astype(y, dt);
    return y;
}

fn logitAt(g: *Graph, logits: Array, k: usize, dt: Dtype) !Array {
    const one = try g.sliceAxis(logits, 0, @intCast(k), @intCast(k + 1));
    const s = try g.reshape(one, &.{ 1, 1, 1 });
    return if (dt == .float32) s else g.astype(s, dt);
}

fn wideRead(g: *Graph, streams: *const [3]Array, logits: Array, norm_w: Array, eps: f32, act: Dtype) !Array {
    var acc: ?Array = null;
    for (0..3) |k| {
        const w = try g.sigmoid(try logitAt(g, logits, k, .float32));
        const term = try g.mul(try g.astype(streams[k], .float32), w);
        acc = if (acc) |a| try g.add(a, term) else term;
    }
    return rmsF32(g, acc.?, norm_w, eps, act);
}

fn wideWrite(g: *Graph, streams: *const [3]Array, write_logit: Array, ret_logit: Array, update: Array, max_forget: f32, act: Dtype) ![3]Array {
    var out: [3]Array = undefined;
    const one = try g.scalar(1.0, .float32);
    for (0..3) |k| {
        const rl = try logitAt(g, ret_logit, k, .float32);
        const sig_neg = try g.sigmoid(try g.neg(rl));
        const retain_f = try g.sub(one, try g.mulScalar(sig_neg, max_forget));
        const wl = try logitAt(g, write_logit, k, .float32);
        const factor_f = try g.mulScalar(try g.sigmoid(wl), 2.0);
        const retain = if (act == .float32) retain_f else try g.astype(retain_f, act);
        const factor = if (act == .float32) factor_f else try g.astype(factor_f, act);
        const keep_term = try g.mul(try g.astype(streams[k], act), retain);
        const add_term = try g.mul(update, factor);
        out[k] = try g.add(keep_term, add_term);
    }
    return out;
}

fn relu2Act(g: *Graph, x: Array, clamp: f32, act: Dtype) !Array {
    var v = try g.astype(x, .float32);
    if (clamp > 0) {
        v = try g.mulScalar(try g.tanh(try g.mulScalar(v, 1.0 / clamp)), clamp);
    }
    const pos = try g.maximum(v, try g.scalar(0.0, .float32));
    const y = try g.square(pos);
    return if (act == .float32) y else g.astype(y, act);
}

fn gdpFallback(g: *Graph, w: *const mdl.GdpW, c: *const config.Config, x: Array, cache: abi.Handle, layer: u32, co: *const abi.CacheOps) !Array {
    const ig = c.gdp;
    const hk: c_int = @intCast(ig.n_qk_heads);
    const hv: c_int = @intCast(ig.n_v_heads);
    const dk: c_int = @intCast(ig.qk_head_dim);
    const dv: c_int = @intCast(ig.v_head_dim);
    const steps: c_int = @intCast(ig.num_householder);
    const kernel: c_int = @intCast(ig.conv_kernel);
    if (hk != hv) return error.UnsupportedGdpGeometry;
    const T = ops.shape(x)[1];
    const qd = hk * dk;
    const kd = hk * steps * dk;
    const vd = hv * steps * dv;
    const cd = qd + kd + vd;

    const qraw = try w.q.forward(g, x);
    const kraw = try w.k.forward(g, x);
    const vraw = try w.v.forward(g, x);
    const qcw = try g.reshape(w.conv_q, &.{ qd, kernel, 1 });
    const kcw = try g.reshape(w.conv_k, &.{ kd, kernel, 1 });
    const vcw = try g.reshape(w.conv_v, &.{ vd, kernel, 1 });
    const cw = try g.concat(&.{ qcw, kcw, vcw }, 0);
    const mixed = try g.concat(&.{ qraw, kraw, vraw }, 2);
    const prev_conv_abi = co.state(cache, layer, .conv);
    const prev_conv: ?Array = if (prev_conv_abi.ctx != null) mx(prev_conv_abi) else null;
    const cv = try conv1d.run(g, mixed, prev_conv, cw, null, 1, cd, kernel, true);
    const q0 = try g.sliceAxis(cv.y, 2, 0, qd);
    const k0 = try g.sliceAxis(cv.y, 2, qd, qd + kd);
    const v0 = try g.sliceAxis(cv.y, 2, qd + kd, cd);
    const q4 = try g.reshape(q0, &.{ 1, T, hk, dk });
    const k5 = try g.reshape(k0, &.{ 1, T, hk, steps, dk });
    const v5 = try g.reshape(try g.astype(v0, .float32), &.{ 1, T, hv, steps, dv });

    const l2q = try g.astype(q4, .float32);
    const qn = try g.mul(l2q, try g.rsqrt(try g.addScalar(try g.sum(try g.square(l2q), -1, true), 1e-6)));
    const l2k = try g.astype(k5, .float32);
    const kn = try g.mul(l2k, try g.rsqrt(try g.addScalar(try g.sum(try g.square(l2k), -1, true), 1e-6)));

    const beta_raw = try w.beta.forward(g, x);
    const beta4 = try g.reshape(try g.astype(beta_raw, .float32), &.{ 1, T, hv, steps });
    const beta = try g.sigmoid(beta4);

    const decay_raw = try g.astype(try w.decay.forward(g, x), .float32);
    const decay = try g.add(decay_raw, w.dt_bias);
    const sp = try g.call(mlx.mlx_log1p, .{try g.exp(decay)});
    const neg = try g.neg(try g.mul(try g.exp(w.a_log), sp));
    const alpha = try g.exp(neg); // [1,T,hv]

    const prev_ssm_abi = co.state(cache, layer, .ssm);
    var state: Array = if (prev_ssm_abi.ctx != null)
        try g.astype(mx(prev_ssm_abi), .float32)
    else
        try g.zeros(&.{ 1, hv, dv, dk }, .float32);

    var outs: std.ArrayList(Array) = .empty;
    defer outs.deinit(g.a);
    const steps_i: usize = @intCast(steps);
    const scale: f32 = 1.0 / @sqrt(@as(f32, @floatFromInt(dk)));
    var t: c_int = 0;
    while (t < T) : (t += 1) {
        const qt = try g.reshape(try g.sliceAxis(qn, 1, t, t + 1), &.{ 1, hv, dk });
        const kt = try g.reshape(try g.sliceAxis(kn, 1, t, t + 1), &.{ 1, hv, steps, dk });
        const vt = try g.reshape(try g.sliceAxis(v5, 1, t, t + 1), &.{ 1, hv, steps, dv });
        const bt = try g.reshape(try g.sliceAxis(beta, 1, t, t + 1), &.{ 1, hv, steps });
        const at = try g.reshape(try g.sliceAxis(alpha, 1, t, t + 1), &.{ 1, hv, 1, 1 });
        state = try g.mul(state, at);
        for (0..steps_i) |j_usize| {
            const j: c_int = @intCast(j_usize);
            const kj = try g.reshape(try g.sliceAxis(kt, 2, j, j + 1), &.{ 1, hv, dk });
            const vj = try g.reshape(try g.sliceAxis(vt, 2, j, j + 1), &.{ 1, hv, dv });
            const bj = try g.reshape(try g.sliceAxis(bt, 2, j, j + 1), &.{ 1, hv, 1 });
            const u = try g.reshape(try g.matmul(state, try g.expandDims(kj, -1)), &.{ 1, hv, dv });
            const err = try g.sub(vj, u);
            const bj4 = try g.expandDims(bj, -1);
            const err3 = try g.expandDims(err, -1);
            const kjr = try g.expandDims(kj, 2);
            const delta = try g.mul(try g.mul(bj4, err3), kjr);
            state = try g.add(state, delta);
        }
        const qs = try g.mulScalar(qt, scale);
        const ot = try g.reshape(try g.matmul(state, try g.expandDims(qs, -1)), &.{ 1, 1, hv, dv });
        try outs.append(g.a, ot);
    }
    const got = if (outs.items.len == 1) outs.items[0] else try g.concat(outs.items, 1); // [1,T,hv,dv]
    const zraw = try w.z.forward(g, x);
    const z4 = try g.reshape(try g.astype(zraw, .float32), &.{ 1, T, hv, dv });
    const gated = try g.mul(try g.mul(got, z4), try g.sigmoid(z4));
    const inv = try g.rsqrt(try g.addScalar(try g.mean(try g.square(gated), -1, true), c.rms_norm_eps));
    const nw = try g.reshape(w.o_norm, &.{ 1, 1, hv, dv });
    const normed = try g.mul(try g.mul(gated, inv), nw);
    const y = try g.reshape(normed, &.{ 1, T, hv * dv });
    const out = try w.o.forward(g, y);

    if (!co.set_state(cache, layer, .conv, ab(cv.window)).isOk()) return error.CacheStateFailed;
    if (!co.set_state(cache, layer, .ssm, ab(state)).isOk()) return error.CacheStateFailed;
    return out;
}

fn gdpForward(g: *Graph, w: *const mdl.GdpW, c: *const config.Config, x: Array, cache: abi.Handle, layer: u32, co: *const abi.CacheOps) !Array {
    const ig = c.gdp;
    const use_gpu = mlx.streamIsGpu(g.s) and ig.n_qk_heads == ig.n_v_heads and @mod(ig.qk_head_dim, 32) == 0;
    if (!use_gpu) return gdpFallback(g, w, c, x, cache, layer, co);
    const hk: c_int = @intCast(ig.n_qk_heads);
    const hv: c_int = @intCast(ig.n_v_heads);
    const dk: c_int = @intCast(ig.qk_head_dim);
    const dv: c_int = @intCast(ig.v_head_dim);
    const steps: c_int = @intCast(ig.num_householder);
    const kernel: c_int = @intCast(ig.conv_kernel);
    const qd = hk * dk;
    const kd = hk * steps * dk;
    const vd = hv * steps * dv;
    const qraw = try w.q.forward(g, x);
    const kraw = try w.k.forward(g, x);
    const vraw = try w.v.forward(g, x);
    const qcw = try g.reshape(w.conv_q, &.{ qd, kernel, 1 });
    const kcw = try g.reshape(w.conv_k, &.{ kd, kernel, 1 });
    const vcw = try g.reshape(w.conv_v, &.{ vd, kernel, 1 });
    const cw = try g.concat(&.{ qcw, kcw, vcw }, 0);
    const beta = try w.beta.forward(g, x);
    const decay = try w.decay.forward(g, x);
    const z = try w.z.forward(g, x);
    const prev_conv_abi = co.state(cache, layer, .conv);
    const prev_ssm_abi = co.state(cache, layer, .ssm);
    const out = try gdp_mod.run(g, .{
        .hk = hk,
        .hv = hv,
        .dk = dk,
        .dv = dv,
        .steps = steps,
        .kernel = kernel,
        .eps = c.rms_norm_eps,
    }, .{
        .q = qraw,
        .k = kraw,
        .v = vraw,
        .beta = beta,
        .decay = decay,
        .z = z,
        .conv_weight = cw,
        .a_log = w.a_log,
        .dt_bias = w.dt_bias,
        .norm_weight = w.o_norm,
        .conv_state = if (prev_conv_abi.ctx != null) mx(prev_conv_abi) else null,
        .state = if (prev_ssm_abi.ctx != null) mx(prev_ssm_abi) else null,
    });
    const gdp_y = if (c.quant.bits != 0) try g.astype(out.y, .bfloat16) else out.y;
    const y = try w.o.forward(g, gdp_y);
    if (!co.set_state(cache, layer, .conv, ab(out.conv_state)).isOk()) return error.CacheStateFailed;
    if (!co.set_state(cache, layer, .ssm, ab(out.state)).isOk()) return error.CacheStateFailed;
    return y;
}

fn dsaForward(g: *Graph, w: *const mdl.DsaWeights, c: *const config.Config, x: Array, cache: abi.Handle, layer: u32, co: *const abi.CacheOps, pos: u32) !Array {
    const sh = ops.shape(x);
    const rows = sh[1];
    const hidden = sh[2];
    const x2 = try g.reshape(x, &.{ rows, hidden });
    const p = try w.project(g, x2);
    const kd = w.head_dim;
    const idd = w.index_dim;
    const kcat = try g.concat(&.{ p.k, p.index_k }, 1);
    const k4 = try g.reshape(kcat, &.{ 1, 1, rows, kd + idd });
    const v4 = try g.reshape(p.v, &.{ 1, 1, rows, kd });
    var view: abi.KvView = .{};
    const v = co.append(cache, layer, ab(k4), ab(v4), 0, .{ .ctx = g.s.ctx }, &view);
    if (!v.isOk()) return error.CacheAppendFailed;
    defer co.release(&view);
    const vk = mx(view.k);
    const vv = mx(view.v);
    const k_main = try g.sliceAxis(vk, 3, 0, kd);
    const ik_row = try g.sliceAxis(vk, 3, kd, kd + idd);
    const keys = ops.shape(vk)[2];
    const ik = try g.reshape(ik_row, &.{ keys, idd });
    const attended = try dsa_blk.attend(g, p.q, k_main, vv, p.index_q, ik, p.weights, @intCast(pos), @intCast(c.dsa.top_k));
    const out2 = try w.output(g, attended);
    return g.reshape(out2, &.{ 1, rows, hidden });
}

fn ffnForward(g: *Graph, dw: *const mdl.DenseFfn, c: *const config.Config, shared: Array, act: Dtype) !Array {
    const sh = ops.shape(shared);
    const T = sh[1];
    const H = sh[2];
    const s2 = try g.astype(try g.reshape(shared, &.{ T, H }), act);
    const up = try dw.up.forward(g, s2);
    const upa = try relu2Act(g, up, c.squared_relu_clamp, act);
    const down = try dw.down.forward(g, upa);
    return g.reshape(down, &.{ 1, T, H });
}

fn gatherMm(g: *Graph, x: Array, bank: *const mdl.Bank, lhs: Array, rhs: Array, sorted: bool) !Array {
    // Dense banks come in checkpoint layout [E, out, in]; gather_mm contracts x @ w.T, so hand it [E, in, out].
    const w = if (bank.dense and bank.lin.w.ctx != null) try g.transpose(bank.lin.w, &.{ 0, 2, 1 }) else bank.lin.w;
    var res = mlx.mlx_array_new();
    experts_mod.gatherExpertMm(&res, x, w, bank.lin.s, bank.lin.b, lhs, rhs, bank.lin.bits, bank.lin.group_size, bank.lin.mode, sorted, g.s) catch |e| {
        _ = mlx.mlx_array_free(res);
        return e;
    };
    return g.adopt(res);
}

pub fn moeForward(g: *Graph, mw: *const mdl.MoeW, c: *const config.Config, routed: Array, shared: Array, act: Dtype) !Array {
    const sh = ops.shape(routed);
    const T = sh[1];
    const H = sh[2];
    const routed2 = try g.reshape(routed, &.{ T, H });
    const shared2 = try g.reshape(shared, &.{ T, H });

    const rf = try g.astype(routed2, .float32);
    const logits = try g.linear(rf, mw.gate, null); // [T,E]
    const scores = try g.sigmoid(logits);
    const keys = try g.add(scores, mw.router_bias);
    const order = try g.argsort(try g.neg(keys), -1);
    const tk: c_int = @intCast(c.moe.top_k);
    const inds = try g.sliceAxis(order, 1, 0, tk);
    const top = try g.takeAlong(scores, inds, 1);
    const denom = try g.sum(top, 1, true);
    const normed = try g.div(top, denom);
    const gates = try g.mulScalar(normed, c.moe.routed_scale);

    const latent = try mw.routed_down.forward(g, routed2);
    const lat_dim: c_int = @intCast(c.moe.latent);
    const x_rep = try g.reshape(latent, &.{ T, 1, 1, lat_dim });
    const h = try gatherMm(g, x_rep, &mw.w1, .{}, inds, false);
    const h_act = try relu2Act(g, h, c.squared_relu_clamp, act);
    const yy = try gatherMm(g, h_act, &mw.w2, .{}, inds, false);
    const y3 = try g.astype(try g.reshape(yy, &.{ T, tk, lat_dim }), .float32);
    const weighted = try g.sum(try g.mul(y3, try g.expandDims(gates, -1)), 1, false);
    const rnorm = try rmsF32(g, weighted, mw.routed_norm, c.rms_norm_eps, act);
    const routed_up = try mw.routed_up.forward(g, rnorm);

    const s2 = try g.astype(shared2, act);
    const sup = try mw.shared_w1.forward(g, s2);
    const supa = try relu2Act(g, sup, c.squared_relu_clamp, act);
    const sdown = try mw.shared_w2.forward(g, supa);
    const out = try g.add(routed_up, sdown);
    return g.reshape(try g.astype(out, act), &.{ 1, T, H });
}

fn runForward(m: *mdl.Model, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    if (f.mode == .batched_rows) return error.BatchedRowsNotDeclared;
    const co = f.cache_ops orelse return error.MissingCacheOps;
    const slots: usize = 1;
    const rows: c_int = @intCast(f.rows);
    const n_ids: usize = if (f.ids.ctx != null) blk: {
        var n: usize = 1;
        for (ops.shape(mx(f.ids))) |d| n *= @intCast(d);
        break :blk n;
    } else f.tokens.len;
    if (f.rows == 0 or n_ids != slots * f.rows or f.positions.len < slots or f.caches.len < slots) return error.ForwardShape;
    if (f.mode == .decode and f.rows != 1) return error.DecodeRows;

    const c = &m.cfg;
    const act = m.act;
    var g = Graph.init(gpa, m.stream);
    defer g.deinit();

    const ids_all: Array = if (f.ids.ctx != null)
        try g.reshape(mx(f.ids), &.{ @intCast(slots), rows })
    else blk: {
        const toks = f.tokens.slice();
        const buf = try g.a.alloc(i32, toks.len);
        defer g.a.free(buf);
        for (toks, 0..) |t, j| buf[j] = @intCast(t);
        break :blk try g.fromSlice(i32, buf, &.{ @intCast(slots), rows });
    };

    var logits_list: std.ArrayList(Array) = .empty;
    defer logits_list.deinit(g.a);
    var hidden_list: std.ArrayList(Array) = .empty;
    defer hidden_list.deinit(g.a);

    for (0..slots) |slot| {
        const ids_slot = try g.sliceAxis(ids_all, 0, @intCast(slot), @intCast(slot + 1));
        const flat_ids = try g.reshape(ids_slot, &.{rows});
        const H: c_int = @intCast(c.hidden_size);
        const emb0 = if (m.embed_dense)
            try g.take(m.embed_raw, flat_ids, 0)
        else
            try embed_blk.gatherRows(&g, &m.embed_lin, flat_ids, .bfloat16);
        const emb = try g.reshape(emb0, &.{ 1, rows, H });
        var streams: [3]Array = .{ emb, emb, emb };
        const cache: abi.Handle = f.caches.slice()[slot];
        const pos: u32 = f.positions.slice()[slot];

        for (m.layers, 0..) |*bw, li| {
            const kind = c.blocks[li];
            const before = streams;
            if (kind.mixer()) {
                const xin = try wideRead(&g, &streams, bw.attn_conn.read_logit, bw.input_norm, c.rms_norm_eps, act);
                const y = if (kind.gdp())
                    try gdpForward(&g, &bw.gdp.?, c, xin, cache, @intCast(li), co)
                else
                    try dsaForward(&g, &bw.dsa.?, c, xin, cache, @intCast(li), co, pos);
                streams = try wideWrite(&g, &streams, bw.attn_conn.write_logit, bw.attn_conn.retention_logit, y, c.residual.max_forget, act);
            }
            if (kind.moe() or kind == .mlp) {
                const shared = try wideRead(&g, &streams, bw.ffn_conn.read_logit, bw.post_norm, c.rms_norm_eps, act);
                const y = if (kind == .mlp)
                    try ffnForward(&g, &bw.dense_ffn.?, c, shared, act)
                else blk: {
                    const routed = try wideRead(&g, &before, bw.shortcut_reader, bw.moe.?.pre_norm, c.rms_norm_eps, act);
                    break :blk try moeForward(&g, &bw.moe.?, c, routed, shared, act);
                };
                streams = try wideWrite(&g, &streams, bw.ffn_conn.write_logit, bw.ffn_conn.retention_logit, y, c.residual.max_forget, act);
            }
        }
        const final = try wideRead(&g, &streams, m.readout_logit, m.norm, c.rms_norm_eps, act);
        if (f.want_hidden) try hidden_list.append(g.a, final);

        if (f.logits != .none) {
            const nrows: c_int = if (f.logits == .last_row) 1 else rows;
            const xin = if (f.logits == .last_row) try g.sliceAxis(final, 1, rows - 1, rows) else final;
            const x2 = try g.reshape(xin, &.{ nrows, H });
            var lg = try m.head.forward(&g, x2);
            if (c.unemb_logits_in_fp32) lg = try g.astype(lg, .float32);
            try logits_list.append(g.a, lg);
        }
    }

    if (f.want_hidden) {
        const hres = if (hidden_list.items.len == 1) hidden_list.items[0] else try g.concat(hidden_list.items, 0);
        const esc = g.escape(hres);
        out.hidden = .{ .ctx = esc.ctx };
    }
    if (f.logits != .none) {
        const lres = if (logits_list.items.len == 1) logits_list.items[0] else try g.concat(logits_list.items, 0);
        const esc = g.escape(lres);
        out.logits = .{ .ctx = esc.ctx };
    }
}

pub fn forward(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *mdl.Model = @ptrCast(@alignCast(mp));
    runForward(m, f, out) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}
