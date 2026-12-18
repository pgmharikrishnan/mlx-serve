//! Loader for the mistral5 plugin: reads every dense, affine and mxfp4 tensor into `Model`.
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const reader_mod = @import("../../sdk/bases/reader.zig");
const config = @import("config.zig");
const mdl = @import("model.zig");
const mtp = @import("mtp.zig");

const gpa = std.heap.c_allocator;
const Reader = reader_mod.Reader;
const Owned = mdl.Owned;
const Array = mdl.Array;
const Linear = mdl.Linear;
const Verdict = abi.Verdict;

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

fn needFmt(r: *Reader, as_f32: bool, o: *Owned, comptime fmt: []const u8, args: anytype) !Array {
    var buf: [256]u8 = undefined;
    return rawOf(r, as_f32, try std.fmt.bufPrint(&buf, fmt, args), o);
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

fn projFmt(r: *Reader, dense: bool, o: *Owned, in_dim: u32, comptime fmt: []const u8, args: anytype) !Linear {
    var buf: [256]u8 = undefined;
    return projOf(r, dense, try std.fmt.bufPrint(&buf, fmt, args), in_dim, o);
}

fn loadConn(r: *Reader, dense: bool, o: *Owned, b: u32, prefix: []const u8) !mdl.Conn {
    var rd: [256]u8 = undefined;
    var wr: [256]u8 = undefined;
    var rt: [256]u8 = undefined;
    return .{
        .read_logit = try rawOf(r, dense, try std.fmt.bufPrint(&rd, "model.layers.{d}.{s}.reader.read_logit", .{ b, prefix }), o),
        .write_logit = try rawOf(r, dense, try std.fmt.bufPrint(&wr, "model.layers.{d}.{s}.writer.write_logit", .{ b, prefix }), o),
        .retention_logit = try rawOf(r, dense, try std.fmt.bufPrint(&rt, "model.layers.{d}.{s}.writer.discount.retention_logit", .{ b, prefix }), o),
    };
}

fn loadGdp(r: *Reader, dense: bool, o: *Owned, c: *const config.Config, b: u32) !mdl.GdpW {
    const g = c.gdp;
    const h = c.hidden_size;
    const od = g.n_v_heads * g.v_head_dim;
    return .{
        .q = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.q_proj", .{b}),
        .k = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.k_proj", .{b}),
        .v = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.v_proj", .{b}),
        .z = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.z_proj", .{b}),
        .beta = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.beta_proj", .{b}),
        .decay = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.decay_proj", .{b}),
        .o = try projFmt(r, dense, o, od, "model.layers.{d}.self_attn.o_proj", .{b}),
        .conv_q = try needFmt(r, dense, o, "model.layers.{d}.self_attn.q_conv1d.weight", .{b}),
        .conv_k = try needFmt(r, dense, o, "model.layers.{d}.self_attn.k_conv1d.weight", .{b}),
        .conv_v = try needFmt(r, dense, o, "model.layers.{d}.self_attn.v_conv1d.weight", .{b}),
        .a_log = try needFmt(r, true, o, "model.layers.{d}.self_attn.decay.A_log", .{b}),
        .dt_bias = try needFmt(r, true, o, "model.layers.{d}.self_attn.decay.dt_bias", .{b}),
        .o_norm = try needFmt(r, true, o, "model.layers.{d}.self_attn.o_norm.weight", .{b}),
    };
}

fn loadDsa(r: *Reader, dense: bool, o: *Owned, c: *const config.Config, b: u32) !mdl.DsaWeights {
    const h = c.hidden_size;
    const heads = c.num_attention_heads;
    const hd = c.head_dim;
    const ih = c.dsa.n_heads;
    const id = c.dsa.head_dim;
    return .{
        .q = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.q_proj", .{b}),
        .k = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.k_proj", .{b}),
        .v = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.v_proj", .{b}),
        .o = try projFmt(r, dense, o, heads * hd, "model.layers.{d}.self_attn.o_proj", .{b}),
        .index_q = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.indexer.wq_b", .{b}),
        .index_k = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.indexer.wk", .{b}),
        .index_weights = try projFmt(r, dense, o, h, "model.layers.{d}.self_attn.indexer.weights_proj", .{b}),
        .q_norm_weight = try needFmt(r, dense, o, "model.layers.{d}.self_attn.indexer.q_input_norm.weight", .{b}),
        .q_norm_bias = try needFmt(r, dense, o, "model.layers.{d}.self_attn.indexer.q_input_norm.bias", .{b}),
        .k_norm_weight = try needFmt(r, dense, o, "model.layers.{d}.self_attn.indexer.k_norm.weight", .{b}),
        .k_norm_bias = try needFmt(r, dense, o, "model.layers.{d}.self_attn.indexer.k_norm.bias", .{b}),
        .heads = @intCast(heads),
        .head_dim = @intCast(hd),
        .index_heads = @intCast(ih),
        .index_dim = @intCast(id),
    };
}

fn loadMoe(r: *Reader, mxr: ?*Reader, dense: bool, o: *Owned, c: *const config.Config, b: u32) !mdl.MoeW {
    const h = c.hidden_size;
    const m = c.moe;
    const w1_full = try std.fmt.allocPrint(gpa, "model.layers.{d}.moe.experts.w1", .{b});
    defer gpa.free(w1_full);
    const w2_full = try std.fmt.allocPrint(gpa, "model.layers.{d}.moe.experts.w2", .{b});
    defer gpa.free(w2_full);
    var w1: mdl.Bank = undefined;
    var w2: mdl.Bank = undefined;
    if (dense) {
        w1 = .{ .lin = .{ .w = try needFmt(r, true, o, "model.layers.{d}.moe.experts.w1.weight", .{b}) }, .dense = true };
        w2 = .{ .lin = .{ .w = try needFmt(r, true, o, "model.layers.{d}.moe.experts.w2.weight", .{b}) }, .dense = true };
    } else {
        const xr = mxr orelse r;
        const l1 = try projOf(xr, false, w1_full, m.latent, o);
        const l2 = try projOf(xr, false, w2_full, m.expert_hidden, o);
        w1 = .{ .lin = l1 };
        w2 = .{ .lin = l2 };
    }
    return .{
        .pre_norm = try needFmt(r, dense, o, "model.layers.{d}.shortcut_moe_pre_norm.weight", .{b}),
        .reader = try needFmt(r, dense, o, "model.layers.{d}.shortcut_moe_reader.read_logit", .{b}),
        .router_bias = try needFmt(r, true, o, "model.layers.{d}.router_biases", .{b}),
        .gate = try needFmt(r, true, o, "model.layers.{d}.moe.gate.weight", .{b}),
        .routed_down = try projFmt(r, dense, o, h, "model.layers.{d}.moe.routed_down_proj", .{b}),
        .routed_norm = try needFmt(r, dense, o, "model.layers.{d}.moe.routed_norm.weight", .{b}),
        .routed_up = try projFmt(r, dense, o, m.latent, "model.layers.{d}.moe.routed_up_proj", .{b}),
        .shared_w1 = try projFmt(r, dense, o, h, "model.layers.{d}.moe.shared_experts.w1", .{b}),
        .shared_w2 = try projFmt(r, dense, o, m.expert_hidden, "model.layers.{d}.moe.shared_experts.w2", .{b}),
        .w1 = w1,
        .w2 = w2,
    };
}

fn loadInner(ctx: *const abi.LoadCtx) !*mdl.Model {
    const c = config.of(ctx.parsed).*;
    const dense = c.quant.bits == 0;
    const s: mlx.mlx_stream = .{ .ctx = ctx.stream.ctx };
    const m = try gpa.create(mdl.Model);
    errdefer gpa.destroy(m);
    m.* = .{
        .cfg = c,
        .stream = s,
        .dense = dense,
        .act = if (dense) .float32 else .bfloat16,
        .embed_dense = dense,
        .norm = .{},
        .readout_logit = .{},
        .head = .{},
        .layers = &.{},
    };
    errdefer m.release();

    var r = try Reader.open(ctx, c.block_json, "");
    defer r.close();

    // Hybrid v2's global mxfp8 block resolves mxfp4 overrides and dense BF16 per weight through the SDK quant
    // params (`fpParamsFromGeometry`). Only an affine global block (v1) needs the secondary mxfp4 reader.
    var mx_reader_opt: ?Reader = null;
    if (!dense and c.quant.mode == .affine) {
        var any_moe = false;
        for (c.blocks[0..c.num_hidden_layers]) |b| if (b.moe()) {
            any_moe = true;
        };
        if (any_moe) mx_reader_opt = try Reader.open(ctx, "{\"bits\":4,\"group_size\":32,\"mode\":\"mxfp4\"}", "");
    }
    defer if (mx_reader_opt) |*mr| mr.close();

    const o = &m.owned;
    const h = c.hidden_size;

    if (dense) {
        m.embed_raw = try rawOf(&r, true, "model.embed_tokens.weight", o);
    } else {
        const e = try r.table("model.embed_tokens", h);
        try o.linear(e);
        m.embed_lin = e;
    }
    m.norm = try rawOf(&r, dense, "model.norm.weight", o);
    m.readout_logit = try rawOf(&r, dense, "model.wide_residual_readout.read_logit", o);
    m.head = try projOf(&r, dense, "lm_head", h, o);
    if (m.head.s.ctx == null) {
        var raw = mlx.mlx_array_new();
        errdefer _ = mlx.mlx_array_free(raw);
        try mlx.check(mlx.mlx_transpose_axes(&raw, m.head.w, &[_]c_int{ 1, 0 }, 2, s));
        m.head_raw = raw;
        try o.own(raw);
    }

    m.layers = try gpa.alloc(mdl.BlockW, c.num_hidden_layers);
    @memset(m.layers, .{});
    for (m.layers, 0..) |*L, i_usize| {
        const b: u32 = @intCast(i_usize);
        const kind = c.blocks[b];
        if (kind.mixer()) {
            L.attn_conn = try loadConn(&r, dense, o, b, "attention_connection");
            L.input_norm = try needFmt(&r, dense, o, "model.layers.{d}.input_layernorm.weight", .{b});
            if (kind.gdp()) {
                L.gdp = try loadGdp(&r, dense, o, &c, b);
            } else {
                L.dsa = try loadDsa(&r, dense, o, &c, b);
            }
        }
        if (kind.moe() or kind == .mlp) {
            L.ffn_conn = try loadConn(&r, dense, o, b, "ffn_connection");
            L.post_norm = try needFmt(&r, dense, o, "model.layers.{d}.post_attention_layernorm.weight", .{b});
            if (kind == .mlp) {
                L.dense_ffn = .{
                    .up = try projFmt(&r, dense, o, h, "model.layers.{d}.mlp.up_proj", .{b}),
                    .down = try projFmt(&r, dense, o, c.intermediate_size, "model.layers.{d}.mlp.down_proj", .{b}),
                };
            } else {
                L.shortcut_reader = try needFmt(&r, dense, o, "model.layers.{d}.shortcut_moe_reader.read_logit", .{b});
                L.moe = try loadMoe(&r, if (mx_reader_opt) |*mr| mr else null, dense, o, &c, b);
            }
        }
    }
    return m;
}

pub fn load(ctx: *const abi.LoadCtx, out: *Verdict) callconv(.c) ?*anyopaque {
    const m = loadInner(ctx) catch |e| {
        out.* = Verdict.named(.failed, @errorName(e));
        return null;
    };
    return m;
}

pub fn unload(mp: *anyopaque) callconv(.c) void {
    const m: *mdl.Model = @ptrCast(@alignCast(mp));
    mtp.freeHead(m.mtp_head);
    m.release();
    gpa.destroy(m);
}
