//! Mistral 5 / NemoChonk (`mistral5`) text-only claims and parse. MLX-free (discovery runs it): the shell, the
//! fused block layout derived from `hybrid_layer_pattern`, and the GDP / DSA / shortcut-MoE geometry the load and
//! forward read. A shape this plugin does not serve is refused `unsupported` by name.

const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const sdk = @import("../../sdk/root.zig");
const generation = @import("../../sdk/config/generation.zig");
const quant_config = @import("../../sdk/config/quantization_config.zig");
const json = @import("../../sdk/config/json.zig");

pub const model_types = [_][]const u8{"mistral5"};
pub const claims = sdk.claimsByType(&model_types);

pub const plugin = sdk.Plugin{
    .name = "mistral5",
    .kind = .model,
    .claims = &model_types,
};

pub const max_layers = 128;

/// One fused block of the converted trunk (a mixer immediately followed by `E` fuses the shortcut MoE).
pub const Block = enum(u8) {
    linear_attention, // M
    full_attention, // *
    mlp, // -
    shortcut_moe_gdp, // ME
    shortcut_moe_attn, // *E

    pub fn mixer(b: Block) bool {
        return b != .mlp;
    }
    pub fn moe(b: Block) bool {
        return b == .shortcut_moe_gdp or b == .shortcut_moe_attn;
    }
    pub fn gdp(b: Block) bool {
        return b == .linear_attention or b == .shortcut_moe_gdp;
    }
    pub fn dsa(b: Block) bool {
        return b == .full_attention or b == .shortcut_moe_attn;
    }
    pub fn label(b: Block) []const u8 {
        return switch (b) {
            .linear_attention => "linear_attention",
            .full_attention => "full_attention",
            .mlp => "mlp",
            .shortcut_moe_gdp => "shortcut_moe_gdp",
            .shortcut_moe_attn => "shortcut_moe_attn",
        };
    }
};

/// Decode a 72-char (or tiny) `hybrid_layer_pattern`: `M` GDP mixer, `*` DSA mixer, `-` dense MLP; an `E` directly
/// after `M`/`*` fuses the shortcut MoE into that block. Returns the fused block count, 0 when malformed.
pub fn decodePattern(pattern: []const u8, out: []Block) usize {
    var n: usize = 0;
    var i: usize = 0;
    while (i < pattern.len) {
        const ch = pattern[i];
        i += 1;
        const kind: Block = switch (ch) {
            'M' => .linear_attention,
            '*' => .full_attention,
            '-' => .mlp,
            else => return 0,
        };
        var b = kind;
        if (kind != .mlp and i < pattern.len and pattern[i] == 'E') {
            i += 1;
            b = if (kind == .linear_attention) .shortcut_moe_gdp else .shortcut_moe_attn;
        }
        if (n == out.len) return 0;
        out[n] = b;
        n += 1;
    }
    return n;
}

pub const Gdp = struct {
    n_qk_heads: u32,
    n_v_heads: u32,
    qk_head_dim: u32,
    v_head_dim: u32,
    conv_kernel: u32,
    num_householder: u32 = 3,
};

pub const Moe = struct {
    experts: u32,
    top_k: u32,
    routed_scale: f32 = 1.0,
    expert_hidden: u32,
    latent: u32,
    shared_experts: u32 = 1,
};

pub const Dsa = struct {
    top_k: u32,
    n_heads: u32,
    head_dim: u32,
    eps: f32,
    rope_head_dim: u32 = 0,
};

pub const Mtp = struct {
    depth: u32,
    dsa: Dsa,
};

pub const Residual = struct {
    num_residuals: u32 = 3,
    max_forget: f32 = 0.1,
};

pub const Config = struct {
    vocab_size: u32,
    hidden_size: u32,
    num_hidden_layers: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    intermediate_size: u32,
    rms_norm_eps: f32,
    rope_theta: f32,
    max_position_embeddings: u32,
    blocks: [max_layers]Block = @splat(.mlp),
    layer_types: [max_layers][]const u8 = @splat("mlp"),
    gdp: Gdp,
    moe: Moe,
    dsa: Dsa,
    residual: Residual,
    mtp: ?Mtp = null,
    squared_relu_clamp: f32 = 16.0,
    unemb_logits_in_fp32: bool = true,
    quant: abi.Quant = .{},
    /// The quant block JSON the reader opens (owned until `freeParsed`).
    block_json: []const u8 = "{}",
    /// The original config.json bytes, for per-module `quantization` overrides (owned until `freeParsed`).
    quant_raw: []const u8 = "",
};

const gpa = std.heap.c_allocator;

fn unsupported(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.unsupported, "mistral5: " ++ why);
}
fn invalid(comptime why: []const u8) abi.Verdict {
    return abi.Verdict.refuse(.failed, "mistral5: " ++ why);
}

const ReadError = error{ Unsupported, Invalid };

fn intOf(o: json.Object, key: []const u8) ReadError!u32 {
    return (try json.intField(o, key)) orelse 0;
}
fn floatOf(o: json.Object, key: []const u8) ReadError!f32 {
    return @floatCast((try json.floatField(o, key)) orelse 0);
}
fn strIs(o: json.Object, key: []const u8, want: []const u8) ReadError!void {
    if (json.field(o, key)) |v| {
        if (v != .string or !std.mem.eql(u8, v.string, want)) return error.Unsupported;
    }
}
fn boolIs(o: json.Object, key: []const u8, want: bool) ReadError!void {
    if (json.field(o, key)) |v| {
        if (v != .bool or v.bool != want) return error.Unsupported;
    }
}

fn readGdp(root: json.Object) ReadError!Gdp {
    const g = json.object(json.field(root, "gdp")) orelse return error.Invalid;
    const out: Gdp = .{
        .n_qk_heads = try intOf(g, "n_qk_heads"),
        .n_v_heads = try intOf(g, "n_v_heads"),
        .qk_head_dim = try intOf(g, "qk_head_dim"),
        .v_head_dim = try intOf(g, "v_head_dim"),
        .conv_kernel = try intOf(g, "conv_kernel_size"),
        .num_householder = if (json.field(g, "num_householder") != null) try intOf(g, "num_householder") else 3,
    };
    if (out.n_qk_heads == 0 or out.n_v_heads == 0 or out.qk_head_dim == 0 or out.v_head_dim == 0 or out.conv_kernel < 2)
        return error.Invalid;
    if (out.num_householder != 3) return error.Unsupported;
    try strIs(g, "output_gate", "mamba2");
    if (json.object(json.field(g, "decay"))) |d| {
        try strIs(d, "activation", "softplus");
        if (json.field(d, "lower_bound")) |v| if (v != .null) return error.Unsupported;
    }
    return out;
}

fn readMoe(root: json.Object) ReadError!Moe {
    const m = json.object(json.field(root, "moe")) orelse return error.Invalid;
    const out: Moe = .{
        .experts = try intOf(m, "num_experts"),
        .top_k = try intOf(m, "num_experts_per_tok"),
        .routed_scale = @floatCast((try json.floatField(m, "routed_scale")) orelse 1.0),
        .expert_hidden = try intOf(m, "expert_hidden_dim"),
        .latent = try intOf(m, "expert_latent_dim"),
        .shared_experts = if (json.field(m, "num_shared_experts") != null) try intOf(m, "num_shared_experts") else 1,
    };
    if (out.experts < 2 or out.top_k == 0 or out.top_k > out.experts or out.expert_hidden == 0 or out.latent == 0)
        return error.Invalid;
    if (out.shared_experts != 1) return error.Unsupported;
    if (json.field(m, "route_every_n") != null and try intOf(m, "route_every_n") != 1) return error.Unsupported;
    if (json.field(m, "first_k_dense_replace") != null and try intOf(m, "first_k_dense_replace") != 0) return error.Unsupported;
    try boolIs(m, "expert_latent_rms_norm", true);
    try boolIs(m, "shortcut_moe_pos1", true);
    try boolIs(m, "use_load_balancing_bias", true);
    try strIs(m, "renorm_strategy", "NORMALIZED_SIGMOID");
    try strIs(m, "router_bias_space", "score");
    if (json.string(json.field(m, "experts_fake_quant"))) |q| if (!std.mem.eql(u8, q, "mxfp4")) return error.Unsupported;
    if (json.field(m, "num_expert_groups") != null and try intOf(m, "num_expert_groups") > 1) return error.Unsupported;
    return out;
}

fn readDsa(root: json.Object) ReadError!Dsa {
    const d = json.object(json.field(root, "dsa")) orelse return error.Invalid;
    const out: Dsa = .{
        .top_k = try intOf(d, "topk"),
        .n_heads = try intOf(d, "n_heads"),
        .head_dim = try intOf(d, "head_dim"),
        .eps = @floatCast((try json.floatField(d, "norm_eps")) orelse 1e-6),
        .rope_head_dim = if (json.field(d, "rope_head_dim") != null) try intOf(d, "rope_head_dim") else 0,
    };
    if (out.top_k == 0 or out.n_heads == 0 or out.head_dim == 0 or !(out.eps > 0)) return error.Invalid;
    if (out.rope_head_dim != 0) return error.Unsupported;
    try boolIs(d, "match_nope", true);
    try boolIs(d, "ssmax_scaling", false);
    return out;
}

fn readMtp(root: json.Object) ReadError!Mtp {
    const m = json.object(json.field(root, "mtp")) orelse return error.Invalid;
    const n_layers = if (json.field(m, "n_layers") != null) try intOf(m, "n_layers") else 1;
    if (n_layers != 1) return error.Unsupported;
    const depth = if (json.field(m, "depth") != null) try intOf(m, "depth") else 1;
    if (depth == 0 or depth > 8) return error.Invalid;
    try strIs(m, "norm_strategy", "megatron");
    try boolIs(m, "is_moe", true);
    try boolIs(m, "shortcut_moe", true);
    if (json.field(m, "nope")) |v| {
        if (v != .string or !std.mem.eql(u8, v.string, "nope")) return error.Unsupported;
    }
    if (json.field(m, "ragged_attention")) |v| if (v != .null) return error.Unsupported;
    if (json.field(m, "dspark")) |v| if (v != .null) return error.Unsupported;
    const dsa = try readDsa(m);
    return .{ .depth = depth, .dsa = dsa };
}

fn readResidual(root: json.Object) ReadError!Residual {
    const r = json.object(json.field(root, "residual")) orelse return error.Invalid;
    const wr = json.object(json.field(r, "wide_residual")) orelse return error.Invalid;
    var out: Residual = .{
        .num_residuals = if (json.field(wr, "num_residuals") != null) try intOf(wr, "num_residuals") else 3,
    };
    if (out.num_residuals != 3) return error.Unsupported;
    try boolIs(wr, "wide_embedding", false);
    if (json.object(json.field(wr, "retention"))) |rt| {
        if (json.field(rt, "max_forget") != null) {
            const f = @as(f32, @floatCast((try json.floatField(rt, "max_forget")) orelse 0.1));
            if (!(f > 0 and f <= 1)) return error.Invalid;
            out.max_forget = f;
        }
    }
    return out;
}

pub fn parse(dir: *const abi.PackDir, config_json: abi.Str, settings_json: abi.Str, span: ?*const abi.LayerSpan, stub: bool, out: *abi.Parsed) callconv(.c) abi.Verdict {
    _ = settings_json;
    if (span != null) return unsupported("a layer span (the cluster split)");
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    const root = json.parseRoot(arena.allocator(), config_json.slice()) catch return invalid("config.json does not parse");
    const mt = json.string(json.field(root, "model_type")) orelse return unsupported("no model_type");
    if (!std.mem.eql(u8, mt, "mistral5")) return unsupported("another model_type");
    if (quant_config.foreign(root) or json.field(root, "quantization_config") != null)
        return unsupported("a quantization_config naming a quant_method");
    if (json.field(root, "expert_quant") != null) return unsupported("expert_quant");
    if (json.field(root, "vision_encoder") != null or json.field(root, "vision_config") != null)
        return unsupported("a vision encoder config (text-only)");
    if (json.boolean(json.field(root, "tie_word_embeddings"))) |t| if (t) return unsupported("tied embeddings");
    if (json.string(json.field(root, "ffn_type"))) |f| if (!std.mem.eql(u8, f, "squared_relu") and !std.mem.eql(u8, f, "relu2")) return unsupported("ffn_type other than squared_relu");

    const pattern = json.string(json.field(root, "hybrid_layer_pattern")) orelse return invalid("no hybrid_layer_pattern");
    var c: Config = undefined;
    c.mtp = null;
    c.blocks = @splat(.mlp);
    c.layer_types = @splat("mlp");
    var nblocks: usize = 0;
    {
        var buf: [max_layers]Block = @splat(.mlp);
        nblocks = decodePattern(pattern, &buf);
        if (nblocks == 0) return invalid("hybrid_layer_pattern is malformed");
        for (buf[0..nblocks], 0..) |b, i| {
            c.blocks[i] = b;
            c.layer_types[i] = b.label();
        }
    }
    if (json.field(root, "layer_types")) |v| {
        if (v != .array or v.array.items.len != nblocks) return invalid("layer_types disagrees with hybrid_layer_pattern");
        for (v.array.items, 0..) |item, i| {
            if (item != .string or !std.mem.eql(u8, item.string, c.layer_types[i]))
                return invalid("layer_types disagrees with hybrid_layer_pattern");
        }
    }
    c.vocab_size = (json.intField(root, "vocab_size") catch return invalid("vocab_size")) orelse return invalid("vocab_size");
    c.hidden_size = (json.intField(root, "hidden_size") catch return invalid("hidden_size")) orelse return invalid("hidden_size");
    c.num_hidden_layers = (json.intField(root, "num_hidden_layers") catch return invalid("num_hidden_layers")) orelse return invalid("num_hidden_layers");
    c.num_attention_heads = (json.intField(root, "num_attention_heads") catch return invalid("num_attention_heads")) orelse return invalid("num_attention_heads");
    c.num_key_value_heads = (json.intField(root, "num_key_value_heads") catch return invalid("num_key_value_heads")) orelse return invalid("num_key_value_heads");
    c.head_dim = (json.intField(root, "head_dim") catch return invalid("head_dim")) orelse return invalid("head_dim");
    c.intermediate_size = (json.intField(root, "intermediate_size") catch return invalid("intermediate_size")) orelse return invalid("intermediate_size");
    c.rms_norm_eps = @floatCast((json.floatField(root, "rms_norm_eps") catch return invalid("rms_norm_eps")) orelse 1e-5);
    c.rope_theta = @floatCast(json.ropeTheta(root, 10000.0) catch return invalid("rope_theta"));
    c.max_position_embeddings = @intCast(@min((json.intField(root, "max_position_embeddings") catch return invalid("max_position_embeddings")) orelse 4096, 1 << 30));
    c.squared_relu_clamp = @floatCast((json.floatField(root, "squared_relu_tanh_clamp_scale") catch return invalid("clamp")) orelse 16.0);
    if (json.boolean(json.field(root, "unemb_logits_in_fp32"))) |u| c.unemb_logits_in_fp32 = u;

    c.gdp = readGdp(root) catch |e| return switch (e) {
        error.Unsupported => unsupported("gdp geometry"),
        error.Invalid => invalid("gdp block"),
    };
    c.moe = readMoe(root) catch |e| return switch (e) {
        error.Unsupported => unsupported("moe geometry"),
        error.Invalid => invalid("moe block"),
    };
    c.dsa = readDsa(root) catch |e| return switch (e) {
        error.Unsupported => unsupported("dsa geometry"),
        error.Invalid => invalid("dsa block"),
    };
    c.residual = readResidual(root) catch |e| return switch (e) {
        error.Unsupported => unsupported("residual geometry"),
        error.Invalid => invalid("residual block"),
    };
    if (json.field(root, "mtp")) |mv| if (mv != .null) {
        c.mtp = readMtp(root) catch |e| return switch (e) {
            error.Unsupported => unsupported("mtp geometry"),
            error.Invalid => invalid("mtp block"),
        };
    };
    if (c.vocab_size == 0 or c.vocab_size > 1 << 22 or c.hidden_size == 0 or c.hidden_size > 1 << 16 or
        c.num_hidden_layers == 0 or c.num_hidden_layers > max_layers or c.num_hidden_layers != nblocks or
        c.num_attention_heads == 0 or c.num_key_value_heads != 1 or c.head_dim == 0 or c.intermediate_size == 0 or
        !(c.rms_norm_eps > 0) or !(c.squared_relu_clamp > 0))
        return unsupported("dimensions out of range");
    if (c.num_attention_heads * c.head_dim == 0) return unsupported("attention head geometry");
    if (c.hidden_size != c.gdp.n_qk_heads * c.gdp.qk_head_dim) return unsupported("GDP qk head geometry");
    if (c.dsa.n_heads * c.dsa.head_dim == 0) return unsupported("DSA indexer geometry");
    if (c.gdp.n_v_heads * c.gdp.v_head_dim == 0) return unsupported("GDP v head geometry");
    for (c.blocks[0..nblocks]) |b| if (b.moe()) {
        if (c.moe.experts < 2) return unsupported("MoE without experts");
    };

    c.quant = json.quantOf(root, "quantization", false) catch |e| return switch (e) {
        error.Unsupported => unsupported("quantization block"),
        error.Invalid => invalid("quantization block"),
    };
    const block_json = json.blockJson(c.quant) catch return invalid("out of memory");
    const quant_raw = gpa.dupe(u8, config_json.slice()) catch {
        gpa.free(block_json);
        return invalid("out of memory");
    };

    var p: abi.Parsed = .{
        .caps = .{ .moe = true, .prompt_last_row = true },
        .cache = .{ .ssm_state = .{ .entries = c.num_hidden_layers, .dtype = .f32 } },
        .shell = .{
            .vocab_size = c.vocab_size,
            .hidden_size = c.hidden_size,
            .intermediate_size = c.intermediate_size,
            .num_hidden_layers = c.num_hidden_layers,
            .num_attention_heads = c.num_attention_heads,
            .num_key_value_heads = c.num_key_value_heads,
            .head_dim = c.head_dim,
            .num_experts_per_tok = c.moe.top_k,
            .moe_intermediate_size = c.moe.expert_hidden,
            .max_position_embeddings = c.max_position_embeddings,
            .context_cap = c.max_position_embeddings,
            .quant = c.quant,
            .act_dtype = if (c.quant.bits == 0) .f32 else .bf16,
            .state_dtype = .f32,
            .model_type = abi.Str.of("mistral5"),
        },
    };
    if (json.intField(root, "bos_token_id") catch null) |id| p.shell.bos = id;
    json.eos(root, &p.shell) catch return invalid("eos_token_id");
    if (c.mtp) |m| p.spec = .{
        .mtp_layout = .in_checkpoint,
        .mtp_default_depth = @intCast(m.depth),
        .mtp_heads = 0,
        .head_reads_final_norm = true,
    };
    if (!stub) generation.apply(dir, &p.shell);
    const cfg = gpa.create(Config) catch {
        gpa.free(block_json);
        gpa.free(quant_raw);
        return invalid("out of memory");
    };
    c.block_json = block_json;
    c.quant_raw = quant_raw;
    cfg.* = c;
    p.private = cfg;
    out.* = p;
    return .ok;
}

pub fn of(p: *const abi.Parsed) *const Config {
    return @ptrCast(@alignCast(p.private.?));
}

pub fn freeParsed(p: *abi.Parsed) callconv(.c) void {
    if (p.private) |ptr| {
        const c: *Config = @ptrCast(@alignCast(ptr));
        gpa.free(c.block_json);
        gpa.free(c.quant_raw);
        gpa.destroy(c);
    }
    p.private = null;
}

// ── tests ──

const testing = std.testing;
const fixture = sdk.fixture;

fn parseJson(js: []const u8, stub: bool, out: *abi.Parsed) abi.Verdict {
    const mem: fixture.MemDir = .{ .files = &.{.{ .name = "config.json", .bytes = js }} };
    const dir = mem.packDir();
    return parse(&dir, abi.Str.of(js), .{}, null, stub, out);
}

pub const tiny_config =
    \\{"model_type":"mistral5","vocab_size":64,"hidden_size":16,"intermediate_size":32,"num_hidden_layers":6,
    \\ "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"rms_norm_eps":1e-5,"rope_theta":10000,
    \\ "max_position_embeddings":256,"tie_word_embeddings":false,"bos_token_id":1,"eos_token_id":[2],
    \\ "hybrid_layer_pattern":"M-M*EME-","squared_relu_tanh_clamp_scale":16,"unemb_logits_in_fp32":true,
    \\ "gdp":{"n_qk_heads":4,"n_v_heads":4,"qk_head_dim":4,"v_head_dim":2,"conv_kernel_size":4,"num_householder":3,
    \\        "output_gate":"mamba2","decay":{"activation":"softplus","lower_bound":null}},
    \\ "dsa":{"topk":4,"n_heads":2,"head_dim":8,"rope_head_dim":0,"match_nope":true,"ssmax_scaling":false,"norm_eps":1e-6},
    \\ "moe":{"num_experts":4,"num_experts_per_tok":2,"routed_scale":3.16,"expert_hidden_dim":16,
    \\        "num_shared_experts":1,"expert_latent_dim":8,"expert_latent_rms_norm":true,"experts_fake_quant":"mxfp4",
    \\        "router_bias_space":"score","renorm_strategy":"NORMALIZED_SIGMOID","shortcut_moe_pos1":true,
    \\        "use_load_balancing_bias":true},
    \\ "residual":{"wide_residual":{"num_residuals":3,"wide_embedding":false,"retention":{"max_forget":0.1}}},
    \\ "mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"shortcut_moe":true,"nope":"nope",
    \\        "dsa":{"topk":4,"n_heads":2,"head_dim":8,"rope_head_dim":0,"match_nope":true,"ssmax_scaling":false,"norm_eps":1e-6}},
    \\ "quantization":{"bits":4,"group_size":64,"mode":"affine"}}
;

test "mistral5 config: a tiny pack with mtp parses its fused blocks and geometry" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(tiny_config, true, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 6), c.num_hidden_layers);
    try testing.expectEqual(Block.linear_attention, c.blocks[0]);
    try testing.expectEqual(Block.mlp, c.blocks[1]);
    try testing.expectEqual(Block.linear_attention, c.blocks[2]);
    try testing.expectEqual(Block.shortcut_moe_attn, c.blocks[3]);
    try testing.expectEqual(Block.shortcut_moe_gdp, c.blocks[4]);
    try testing.expectEqual(Block.mlp, c.blocks[5]);
    try testing.expectEqual(@as(u32, 4), c.gdp.conv_kernel);
    try testing.expectEqual(@as(u32, 4), p.shell.quant.bits);
    try testing.expectEqual(@as(u32, 2), p.shell.eos[0]);
    try testing.expectEqual(@as(i64, 1), p.shell.bos);
    try testing.expect(c.mtp != null and c.mtp.?.depth == 3 and c.mtp.?.dsa.top_k == 4);
    try testing.expectEqual(abi.MtpLayout.in_checkpoint, p.spec.mtp_layout);
    try testing.expectEqual(@as(u8, 3), p.spec.mtp_default_depth);
    try testing.expectEqual(@as(u32, 0), p.spec.mtp_heads);
    try testing.expect(p.spec.head_reads_final_norm);
}

test "mistral5 config: a pack without mtp serves trunk-only and malformed mtp blocks are refused" {
    const mtp_chunk =
        \\ "mtp":{"n_layers":1,"depth":3,"norm_strategy":"megatron","is_moe":true,"shortcut_moe":true,"nope":"nope",
        \\        "dsa":{"topk":4,"n_heads":2,"head_dim":8,"rope_head_dim":0,"match_nope":true,"ssmax_scaling":false,"norm_eps":1e-6}},
    ;
    const no_mtp = std.mem.replaceOwned(u8, testing.allocator, tiny_config, mtp_chunk, "") catch unreachable;
    defer testing.allocator.free(no_mtp);
    {
        var p: abi.Parsed = .{};
        try testing.expect(parseJson(no_mtp, true, &p).isOk());
        defer freeParsed(&p);
        try testing.expect(of(&p).mtp == null);
        try testing.expectEqual(abi.MtpLayout.none, p.spec.mtp_layout);
    }
    const bad = [_][2][]const u8{
        .{ "\"depth\":3", "\"depth\":3,\"n_layers\":2" },
        .{ "\"norm_strategy\":\"megatron\"", "\"norm_strategy\":\"rms\"" },
        .{ "\"is_moe\":true", "\"is_moe\":false" },
        .{ "\"nope\":\"nope\"", "\"nope\":\"rope\"" },
    };
    for (bad) |pair| {
        const js = std.mem.replaceOwned(u8, testing.allocator, tiny_config, pair[0], pair[1]) catch unreachable;
        defer testing.allocator.free(js);
        var p: abi.Parsed = .{};
        const v = parseJson(js, true, &p);
        try testing.expect(!v.isOk());
    }
}

test "mistral5 config: vision, bad MTP, quant_config and foreign geometry are refused by name" {
    const cases = [_][]const u8{
        "{\"model_type\":\"mistral5\",\"vision_encoder\":{}}",
        "{\"model_type\":\"mistral5\",\"mtp\":{}}",
        "{\"model_type\":\"mistral5\",\"quantization_config\":{\"quant_method\":\"exl3\"}}",
        "{\"model_type\":\"mistral5\",\"ffn_type\":\"swiglu\"}",
        "{\"model_type\":\"mistral5\",\"hybrid_layer_pattern\":\"X\"}",
    };
    for (cases) |js| {
        var p: abi.Parsed = .{};
        const v = parseJson(js, true, &p);
        try testing.expect(!v.isOk());
        try testing.expect(v.why.len > 0 and p.private == null);
    }
}

test "mistral5 config: the real Nano fixture decodes 44 fused blocks" {
    var p: abi.Parsed = .{};
    try testing.expect(parseJson(@embedFile("../../fixtures/model-configs/mistral5-nano.json"), true, &p).isOk());
    defer freeParsed(&p);
    const c = of(&p);
    try testing.expectEqual(@as(u32, 44), c.num_hidden_layers);
    try testing.expectEqual(@as(u32, 3072), c.hidden_size);
    try testing.expectEqual(@as(u32, 512), c.moe.experts);
    try testing.expect(c.blocks[0] == .linear_attention and c.blocks[5] == .shortcut_moe_attn);
    try testing.expect(c.blocks[1] == .mlp and c.blocks[43] == .mlp);
    try testing.expect(c.mtp == null);
    try testing.expectEqual(abi.MtpLayout.none, p.spec.mtp_layout);
}
