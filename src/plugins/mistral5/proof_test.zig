//! Tiny-pack parity check for mistral5 against the embedded f32 oracle logits, trunk and MTP head.
const std = @import("std");
const plugin = @import("plugin.zig");
const abi = @import("../../abi/plugin.zig");
const ops = @import("../../mlx/ops.zig");
const conformance = @import("../../sdk/testing/conformance.zig");
const test_cache = @import("../../sdk/testing/cache_ops.zig");

const testing = std.testing;

test "mistral5 plugin: tiny pack logits match the embedded oracle" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fx = try plugin.conformanceFixture(a);
    var pack = try conformance.Loaded.open(testing.io, a, "mistral5", &plugin.table, fx);
    defer pack.close();

    var cache = try test_cache.TestCache.init(testing.allocator, pack.parsed.shell.num_hidden_layers);
    defer cache.deinit();
    const tokens = [_]u32{ 1, 7, 3, 11, 5 };
    const slots = [_]u32{0};
    const positions = [_]u32{0};
    const handles = [_]abi.Handle{cache.handle()};
    var fo: abi.ForwardOut = .{};
    const v = plugin.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .all_rows,
        .rows = 5,
        .tokens = .of(&tokens),
        .slots = .of(&slots),
        .positions = .of(&positions),
        .caches = .of(&handles),
        .cache_ops = &test_cache.ops,
    }, &fo);
    try testing.expect(v.isOk());
    const got = try conformance.consumeF32(a, fo.logits);

    const doc = try std.json.parseFromSlice(std.json.Value, a, @embedFile("fixtures/mistral5-tiny/logits.json"), .{});
    const rows = doc.value.object.get("logits").?.array.items;
    const vocab: usize = @intCast(pack.parsed.shell.vocab_size);
    try testing.expectEqual(rows.len * vocab, got.len);
    var max_diff: f32 = 0;
    for (rows, 0..) |row, r| {
        var c: usize = 0;
        while (c < vocab) : (c += 1) {
            const want: f32 = @floatCast(row.array.items[c].float);
            max_diff = @max(max_diff, @abs(got[r * vocab + c] - want));
        }
    }
    try testing.expect(max_diff <= 5e-5);
}

test "mistral5 plugin: tiny pack mtp head hidden matches the embedded oracle (history + chained drafts)" {
    var arena = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const fx = try plugin.conformanceFixture(a);
    var pack = try conformance.Loaded.open(testing.io, a, "mistral5", &plugin.table, fx);
    defer pack.close();

    // Trunk forward with the final readout-normed hidden rows the head reads.
    var tcache = try test_cache.TestCache.init(testing.allocator, pack.parsed.shell.num_hidden_layers);
    defer tcache.deinit();
    const tokens = [_]u32{ 1, 7, 3, 11, 5 };
    const slots = [_]u32{0};
    const tpos = [_]u32{0};
    const thandles = [_]abi.Handle{tcache.handle()};
    var fo: abi.ForwardOut = .{};
    const tv = plugin.table.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .none,
        .want_hidden = true,
        .rows = 5,
        .tokens = .of(&tokens),
        .slots = .of(&slots),
        .positions = .of(&tpos),
        .caches = .of(&thandles),
        .cache_ops = &test_cache.ops,
    }, &fo);
    try testing.expect(tv.isOk());
    try testing.expect(fo.hidden.ctx != null);

    var g = ops.Graph.init(a, pack.stream);
    defer g.deinit();
    const hidden_all = try g.adopt(.{ .ctx = fo.hidden.ctx });
    const H: c_int = @intCast(pack.parsed.shell.hidden_size);

    const hooks = plugin.table.spec.?.head.?;
    const ctx: abi.LoadCtx = .{
        .model_dir = abi.Str.of(pack.staged.path),
        .dir = &pack.staged.dir,
        .parsed = &pack.parsed,
        .stream = .{ .ctx = pack.stream.ctx },
    };
    const lv = hooks.load(pack.model, &ctx);
    if (!lv.isOk()) {
        std.debug.print("mtp load: {s}\n", .{lv.why.slice()});
        return error.MtpLoadFailed;
    }

    var hcache = try test_cache.TestCache.init(testing.allocator, 1);
    defer hcache.deinit();
    const hhandles = [_]abi.Handle{hcache.handle()};

    // History rows: (token t+1, hidden t) for t = 0..4.
    const hist_ids = try g.fromSlice(i32, &[_]i32{ 7, 3, 11, 5 }, &.{ 1, 4 });
    const hist_hidden = try g.slice(hidden_all, &.{ 0, 0, 0 }, &.{ 1, 4, H });
    var hpos = [_]u32{0};
    var ho: abi.ForwardOut = .{};
    const hv = hooks.forward(pack.model, &.{
        .mode = .prefill,
        .logits = .none,
        .want_hidden = false,
        .rows = 4,
        .tokens = .{},
        .ids = .{ .ctx = hist_ids.ctx },
        .positions = .of(&hpos),
        .caches = .of(&hhandles),
        .cache_ops = &test_cache.ops,
        .hidden_in = .{ .ctx = hist_hidden.ctx },
        .head = 0,
    }, &ho);
    try testing.expect(hv.isOk());
    try testing.expect(ho.hidden.ctx == null);

    const doc = try std.json.parseFromSlice(std.json.Value, a, @embedFile("fixtures/mistral5-tiny/mtp_logits.json"), .{});
    const steps = doc.value.object.get("steps").?.array.items;
    var cur_id: i32 = @intCast(doc.value.object.get("t1").?.integer);
    var cur_hidden = try g.slice(hidden_all, &.{ 0, 4, 0 }, &.{ 1, 5, H });
    var pos: u32 = 4;
    for (steps, 0..) |step, si| {
        const step_ids = try g.fromSlice(i32, &[_]i32{cur_id}, &.{ 1, 1 });
        var spos = [_]u32{pos};
        var so: abi.ForwardOut = .{};
        const sv = hooks.forward(pack.model, &.{
            .mode = .decode,
            .logits = .last_row,
            .want_hidden = true,
            .rows = 1,
            .tokens = .{},
            .ids = .{ .ctx = step_ids.ctx },
            .positions = .of(&spos),
            .caches = .of(&hhandles),
            .cache_ops = &test_cache.ops,
            .hidden_in = .{ .ctx = cur_hidden.ctx },
            .head = 0,
        }, &so);
        if (!sv.isOk()) {
            std.debug.print("mtp step {d}: {s}\n", .{ si, sv.why.slice() });
            return error.MtpForwardFailed;
        }
        try testing.expect(so.hidden.ctx != null);
        cur_hidden = try g.adopt(.{ .ctx = so.hidden.ctx });
        const got_h = try conformance.consumeF32(a, .{ .ctx = g.escape(cur_hidden).ctx });
        const want_h = step.object.get("hidden").?.array.items[0].array.items;
        try testing.expectEqual(want_h.len, got_h.len);
        var max_diff: f32 = 0;
        for (want_h, got_h) |w, gg| {
            const want: f32 = @floatCast(w.float);
            max_diff = @max(max_diff, @abs(gg - want));
        }
        try testing.expect(max_diff <= 1e-4);
        cur_id = @intCast(step.object.get("argmax").?.integer);
        pos += 1;
    }
}
