//! The mistral5 model plugin: loader, cache layout and forward over the wide-residual hybrid trunk.
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const mlx = @import("../../mlx/ffi.zig");
const config = @import("config.zig");
const load_mod = @import("load.zig");
const forward_mod = @import("forward.zig");
const mtp = @import("mtp.zig");
const mdl = @import("model.zig");
const trunk_weight = @import("../../sdk/bases/blocks/trunk_weight.zig");
const quant_abi = @import("../../abi/quant.zig");

pub const plugin = config.plugin;

pub const table = abi.ModelTable{
    .name = abi.Str.of(plugin.name),
    .claims = config.claims,
    .parse = &config.parse,
    .free_parsed = &config.freeParsed,
    .bill = &bill,
    .load = &load_mod.load,
    .unload = &load_mod.unload,
    .forward = &forward_mod.forward,
    .cache = &.{ .layout = &layout },
    .spec = &.{ .head = &mtp.hooks, .trunk_weight = &trunkWeight },
    .weights = &.{},
};

fn trunkWeight(mp: *anyopaque, which: abi.TrunkWeight, out: *quant_abi.Weight) callconv(.c) abi.Verdict {
    const m: *mdl.Model = @ptrCast(@alignCast(mp));
    const l: mdl.Linear = switch (which) {
        .embed => if (m.embed_dense) mdl.Linear{ .w = m.embed_raw } else m.embed_lin,
        .head => if (m.head_raw.ctx != null) mdl.Linear{ .w = m.head_raw } else m.head,
    };
    trunk_weight.trunkWeight(&l, out);
    return .ok;
}

fn bill(_: *const abi.Parsed, _: *const abi.Shape, out: *abi.Bill) callconv(.c) void {
    out.* = .{};
}

fn layout(p: *const abi.Parsed, span: ?*const abi.LayerSpan, out: [*]abi.LayerCache, cap: u32) callconv(.c) u32 {
    _ = span;
    const c = config.of(p);
    const n = @min(c.num_hidden_layers, cap);
    for (out[0..n], 0..) |*o, i| {
        const b = c.blocks[i];
        if (!b.mixer()) {
            o.* = .{ .kind = .none };
        } else if (b.gdp()) {
            o.* = .{ .kind = .ssm, .window = c.gdp.conv_kernel };
        } else {
            o.* = .{
                .kind = .full,
                .nope = true,
                .kv_heads = c.num_key_value_heads,
                .k_dim = c.head_dim + c.dsa.head_dim,
                .v_dim = c.head_dim,
            };
        }
    }
    return n;
}

pub fn conformanceFixture(a: std.mem.Allocator) !sdk.fixture.Fixture {
    return .{ .files = try a.dupe(sdk.fixture.File, &.{
        .{ .name = "config.json", .bytes = @embedFile("fixtures/mistral5-tiny/config.json") },
        .{ .name = "model.safetensors", .bytes = @embedFile("fixtures/mistral5-tiny/model.safetensors") },
    }) };
}
