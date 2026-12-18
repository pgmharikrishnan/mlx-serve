//! Mistral 5 / NemoChonk MTP head behind `SpecHooks.head`: the checkpoint's single `mtp.*` layer
//! (megatron `norm_e`/`norm_h`, one DSA + latent shortcut-MoE block, shared trunk embedding and lm_head).
//! Row p pairs token p+1 (`Forward.ids`) with the trunk's final readout-normed hidden p (`Forward.hidden_in`);
//! the last row's post-`mtp.norm` hidden is written to `out.hidden` and the engine projects it through the trunk
//! head. History rows append K/V (and the indexer key) only; the head's cache is layer 0 of `caches[0]`.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const config = @import("config.zig");
const mdl = @import("model.zig");
const fwd = @import("forward.zig");
const reader_mod = @import("../../sdk/bases/reader.zig");
const Resident = @import("../../sdk/weights/resident.zig").Resident;
const embed_blk = @import("../../sdk/bases/blocks/embed.zig");
const dsa_blk = @import("../../sdk/blocks/attention/mistral_dsa.zig");

const gpa = std.heap.c_allocator;
const Reader = reader_mod.Reader;
const Owned = mdl.Owned;
const Array = mdl.Array;
const Linear = mdl.Linear;
const Graph = ops.Graph;
const Verdict = abi.Verdict;

fn ab(x: Array) abi.Array {
    return .{ .ctx = x.ctx };
}
fn mx(x: abi.Array) Array {
    return .{ .ctx = x.ctx };
}

pub const Head = struct {
    owned: Owned = .{},
    linear: Linear,
    norm_e: Array,
    norm_h: Array,
    input_norm: Array,
    post_norm: Array,
    pre_norm: Array,
    norm: Array,
    dsa: dsa_blk.Weights,
    moe: mdl.MoeW,
    top_k: u32,

    pub fn deinit(h: *Head) void {
        h.owned.deinit();
    }
};

pub fn freeHead(p: ?*anyopaque) void {
    if (p) |q| {
        const h: *Head = @ptrCast(@alignCast(q));
        h.deinit();
        gpa.destroy(h);
    }
}

fn castF32(a: Array, s: mlx.mlx_stream) !Array {
    var out = mlx.mlx_array_new();
    errdefer _ = mlx.mlx_array_free(out);
    try mlx.check(mlx.mlx_astype(&out, a, .float32, s));
    return out;
}

fn rawOf(r: *Reader, as_f32: bool, full: []const u8, o: *Owned) !Array {
    var a = try r.need(full);
    try o.own(a);
    if (as_f32) {
        a = try castF32(a, r.s);
        try o.own(a);
    }
    return a;
}

fn projOf(r: *Reader, dense: bool, base: []const u8, in_dim: u32, o: *Owned) !Linear {
    var l = try r.proj(base, in_dim);
    if (dense) {
        const old = l;
        try o.linear(old);
        l.w = try castF32(old.w, r.s);
        try o.own(l.w);
        return l;
    }
    try o.linear(l);
    return l;
}

/// Loads the pack's `mtp.*` head; `error.MissingMtpWeight` when the config or pack carries none.
pub fn load(ctx: *const abi.LoadCtx, c: *const config.Config) !*Head {
    const mc = c.mtp orelse return error.MissingMtpWeight;
    var res = Resident.adopt(try reader_mod.headWeights(ctx, &.{}, "mtp.linear.weight", "mtp."));
    defer res.deinit();
    const src = res.source();
    var lctx = ctx.*;
    lctx.weights = &src;
    var r = try Reader.open(&lctx, c.block_json, "");
    defer r.close();
    if (!r.has("mtp.linear.weight")) return error.MissingMtpWeight;

    const dense = c.quant.bits == 0;
    // The global mxfp8 reader resolves hybrid mxfp4/BF16 modules per weight; only v1 affine needs the mxfp4 reader.
    var mx_reader: ?Reader = null;
    if (!dense and c.quant.mode == .affine) mx_reader = try Reader.open(&lctx, "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\"}", "");
    defer if (mx_reader) |*mr| mr.close();

    const h = try gpa.create(Head);
    errdefer gpa.destroy(h);
    var own: Owned = .{};
    errdefer own.deinit();

    const hidden = c.hidden_size;
    const heads = c.num_attention_heads;
    const hd = c.head_dim;
    const ih = mc.dsa.n_heads;
    const id = mc.dsa.head_dim;
    const p = "mtp.layers.0";

    var w1: mdl.Bank = undefined;
    var w2: mdl.Bank = undefined;
    if (dense) {
        w1 = .{ .lin = .{ .w = try rawOf(&r, true, "mtp.layers.0.moe.experts.w1.weight", &own) }, .dense = true };
        w2 = .{ .lin = .{ .w = try rawOf(&r, true, "mtp.layers.0.moe.experts.w2.weight", &own) }, .dense = true };
    } else {
        const xr: *Reader = if (mx_reader) |*mr| mr else &r;
        w1 = .{ .lin = try projOf(xr, false, "mtp.layers.0.moe.experts.w1", c.moe.latent, &own) };
        w2 = .{ .lin = try projOf(xr, false, "mtp.layers.0.moe.experts.w2", c.moe.expert_hidden, &own) };
    }

    var nb: [160]u8 = undefined;
    const dsa: dsa_blk.Weights = .{
        .q = try projOf(&r, dense, "mtp.layers.0.self_attn.q_proj", hidden, &own),
        .k = try projOf(&r, dense, "mtp.layers.0.self_attn.k_proj", hidden, &own),
        .v = try projOf(&r, dense, "mtp.layers.0.self_attn.v_proj", hidden, &own),
        .o = try projOf(&r, dense, "mtp.layers.0.self_attn.o_proj", heads * hd, &own),
        .index_q = try projOf(&r, dense, "mtp.layers.0.self_attn.indexer.wq_b", hidden, &own),
        .index_k = try projOf(&r, dense, "mtp.layers.0.self_attn.indexer.wk", hidden, &own),
        .index_weights = try projOf(&r, dense, "mtp.layers.0.self_attn.indexer.weights_proj", hidden, &own),
        .q_norm_weight = try rawOf(&r, dense, "mtp.layers.0.self_attn.indexer.q_input_norm.weight", &own),
        .q_norm_bias = try rawOf(&r, dense, "mtp.layers.0.self_attn.indexer.q_input_norm.bias", &own),
        .k_norm_weight = try rawOf(&r, dense, "mtp.layers.0.self_attn.indexer.k_norm.weight", &own),
        .k_norm_bias = try rawOf(&r, dense, "mtp.layers.0.self_attn.indexer.k_norm.bias", &own),
        .heads = @intCast(heads),
        .head_dim = @intCast(hd),
        .index_heads = @intCast(ih),
        .index_dim = @intCast(id),
    };
    const moe: mdl.MoeW = .{
        .pre_norm = .{},
        .reader = .{},
        .router_bias = try rawOf(&r, true, try std.fmt.bufPrint(&nb, "{s}.router_biases", .{p}), &own),
        .gate = try rawOf(&r, true, try std.fmt.bufPrint(&nb, "{s}.moe.gate.weight", .{p}), &own),
        .routed_down = try projOf(&r, dense, try std.fmt.bufPrint(&nb, "{s}.moe.routed_down_proj", .{p}), hidden, &own),
        .routed_norm = try rawOf(&r, dense, try std.fmt.bufPrint(&nb, "{s}.moe.routed_norm.weight", .{p}), &own),
        .routed_up = try projOf(&r, dense, try std.fmt.bufPrint(&nb, "{s}.moe.routed_up_proj", .{p}), c.moe.latent, &own),
        .shared_w1 = try projOf(&r, dense, try std.fmt.bufPrint(&nb, "{s}.moe.shared_experts.w1", .{p}), hidden, &own),
        .shared_w2 = try projOf(&r, dense, try std.fmt.bufPrint(&nb, "{s}.moe.shared_experts.w2", .{p}), c.moe.expert_hidden, &own),
        .w1 = w1,
        .w2 = w2,
    };
    const lin = try projOf(&r, dense, "mtp.linear", 2 * hidden, &own);
    const norm_e = try rawOf(&r, dense, "mtp.norm_e.weight", &own);
    const norm_h = try rawOf(&r, dense, "mtp.norm_h.weight", &own);
    const input_norm = try rawOf(&r, dense, try std.fmt.bufPrint(&nb, "{s}.input_layernorm.weight", .{p}), &own);
    const post_norm = try rawOf(&r, dense, try std.fmt.bufPrint(&nb, "{s}.post_attention_layernorm.weight", .{p}), &own);
    const pre_norm = try rawOf(&r, dense, try std.fmt.bufPrint(&nb, "{s}.shortcut_moe_pre_norm.weight", .{p}), &own);
    const norm = try rawOf(&r, dense, "mtp.norm.weight", &own);
    h.* = .{
        .owned = own,
        .linear = lin,
        .norm_e = norm_e,
        .norm_h = norm_h,
        .input_norm = input_norm,
        .post_norm = post_norm,
        .pre_norm = pre_norm,
        .norm = norm,
        .dsa = dsa,
        .moe = moe,
        .top_k = mc.dsa.top_k,
    };
    return h;
}

fn tokenIds(g: *Graph, f: *const abi.Forward, rows: c_int) !Array {
    if (f.ids.ctx != null) return g.reshape(mx(f.ids), &.{rows});
    const toks = f.tokens.slice();
    const buf = try g.a.alloc(i32, toks.len);
    defer g.a.free(buf);
    for (toks, 0..) |t, i| buf[i] = @intCast(t);
    return g.fromSlice(i32, buf, &.{rows});
}

/// One row block: `kv_only` appends the block's K/V/indexer key rows only; otherwise the full layer returns its
/// post-`mtp.norm` hidden `[1, rows, H]`.
fn runMtp(g: *Graph, m: *mdl.Model, h: *const Head, ids: Array, hidden: Array, cache: abi.Handle, co: *const abi.CacheOps, pos: u32, kv_only: bool) !Array {
    const c = &m.cfg;
    const act = m.act;
    const eps = c.rms_norm_eps;
    const rows = ops.shape(ids)[0];
    const H: c_int = @intCast(c.hidden_size);
    const emb0 = if (m.embed_dense)
        try g.take(m.embed_raw, ids, 0)
    else
        try embed_blk.gatherRows(g, &m.embed_lin, ids, .bfloat16);
    const emb = try g.reshape(emb0, &.{ 1, rows, H });
    const e = try fwd.rmsF32(g, emb, h.norm_e, eps, act);
    const hh = try fwd.rmsF32(g, hidden, h.norm_h, eps, act);
    const cat = try g.concat(&.{ e, hh }, 2);
    const x = try h.linear.forward(g, cat);
    const a = try fwd.rmsF32(g, x, h.input_norm, eps, act);
    const a2 = try g.reshape(a, &.{ rows, H });
    const p = try h.dsa.project(g, a2);
    const kd = h.dsa.head_dim;
    const idd = h.dsa.index_dim;
    const kcat = try g.concat(&.{ p.k, p.index_k }, 1);
    const k4 = try g.reshape(kcat, &.{ 1, 1, rows, kd + idd });
    const v4 = try g.reshape(p.v, &.{ 1, 1, rows, kd });
    var view: abi.KvView = .{};
    const av = co.append(cache, 0, ab(k4), ab(v4), 0, .{ .ctx = g.s.ctx }, &view);
    if (!av.isOk()) return error.CacheAppendFailed;
    defer co.release(&view);
    if (kv_only) return .{ .ctx = null };
    const vk = mx(view.k);
    const vv = mx(view.v);
    const k_main = try g.sliceAxis(vk, 3, 0, kd);
    const ik_row = try g.sliceAxis(vk, 3, kd, kd + idd);
    const keys = ops.shape(vk)[2];
    const ik = try g.reshape(ik_row, &.{ keys, idd });
    const attended = try dsa_blk.attend(g, p.q, k_main, vv, p.index_q, ik, p.weights, @intCast(pos), @intCast(h.top_k));
    const out2 = try h.dsa.output(g, attended);
    const attn = try g.reshape(out2, &.{ 1, rows, H });
    const residual = try g.add(x, attn);
    const f = try fwd.rmsF32(g, residual, h.post_norm, eps, act);
    const routed_in = try fwd.rmsF32(g, x, h.pre_norm, eps, act);
    const moe = try fwd.moeForward(g, &h.moe, c, routed_in, f, act);
    return fwd.rmsF32(g, try g.add(residual, moe), h.norm, eps, act);
}

pub fn runForward(m: *mdl.Model, h: *const Head, f: *const abi.Forward, out: *abi.ForwardOut) !void {
    if (f.mode == .batched_rows) return error.BatchedRowsNotDeclared;
    const co = f.cache_ops orelse return error.MissingCacheOps;
    if (f.caches.len != 1 or f.positions.len < 1) return error.ForwardShape;
    if (f.hidden_in.ctx == null or f.head != 0) return error.ForwardShape;
    const rows: c_int = @intCast(f.rows);
    if (rows < 1) return error.ForwardShape;
    var g = Graph.init(gpa, m.stream);
    defer g.deinit();
    const ids = try tokenIds(&g, f, rows);
    const hidden = mx(f.hidden_in);
    const hs = ops.shape(hidden);
    const H: c_int = @intCast(m.cfg.hidden_size);
    if (hs.len != 3 or hs[1] != rows or hs[2] != H) return error.ForwardShape;
    const cache = f.caches.slice()[0];
    const start = f.positions.slice()[0];
    var y: Array = .{ .ctx = null };
    if (f.logits == .last_row and rows > 1) {
        const lead = rows - 1;
        _ = try runMtp(&g, m, h, try g.slice(ids, &.{0}, &.{lead}), try g.slice(hidden, &.{ 0, 0, 0 }, &.{ 1, lead, H }), cache, co, start, true);
        y = try runMtp(&g, m, h, try g.slice(ids, &.{lead}, &.{rows}), try g.slice(hidden, &.{ 0, lead, 0 }, &.{ 1, rows, H }), cache, co, start + @as(u32, @intCast(lead)), false);
    } else {
        const kv_only = f.logits == .none and !f.want_hidden;
        y = try runMtp(&g, m, h, ids, hidden, cache, co, start, kv_only);
        if (kv_only) return;
        if (rows > 1) y = try g.slice(y, &.{ 0, rows - 1, 0 }, &.{ 1, rows, H });
    }
    const esc = g.escape(y);
    out.hidden = .{ .ctx = esc.ctx };
}

fn noop(_: *anyopaque, _: u32) callconv(.c) Verdict {
    return .ok;
}
fn release(_: *anyopaque, _: u32) callconv(.c) void {}
fn truncate(_: *anyopaque, _: u32, _: u64) callconv(.c) void {}
fn adopt(_: *anyopaque, _: u32, _: abi.Handle) callconv(.c) Verdict {
    return .ok;
}
fn select(_: *anyopaque, _: abi.Array, _: *abi.Array) callconv(.c) Verdict {
    return Verdict.refuse(.unsupported, "the engine selects drafts");
}
fn bill(_: *const abi.Parsed) callconv(.c) u64 {
    return 0;
}
fn loadHook(mp: *anyopaque, ctx: *const abi.LoadCtx) callconv(.c) Verdict {
    const m: *mdl.Model = @ptrCast(@alignCast(mp));
    if (m.mtp_head != null) return .ok;
    const head = load(ctx, &m.cfg) catch |e| return Verdict.named(.failed, @errorName(e));
    m.mtp_head = head;
    return .ok;
}
fn forwardHook(mp: *anyopaque, f: *const abi.Forward, out: *abi.ForwardOut) callconv(.c) Verdict {
    const m: *mdl.Model = @ptrCast(@alignCast(mp));
    const p = m.mtp_head orelse return Verdict.refuse(.failed, "MTP head not loaded");
    const h: *const Head = @ptrCast(@alignCast(p));
    runForward(m, h, f, out) catch |e| return Verdict.named(.failed, @errorName(e));
    return .ok;
}

pub const hooks: abi.HeadHooks = .{
    .load = &loadHook,
    .activate = &noop,
    .release = &release,
    .forward = &forwardHook,
    .truncate = &truncate,
    .adopt = &adopt,
    .mark = &release,
    .draft_select = &select,
    .bill = &bill,
};
