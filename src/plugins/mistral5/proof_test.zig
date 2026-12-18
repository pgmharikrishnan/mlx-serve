//! Tiny-pack parity check for mistral5 against the embedded f32 oracle logits.
const std = @import("std");
const plugin = @import("plugin.zig");
const abi = @import("../../abi/plugin.zig");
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
