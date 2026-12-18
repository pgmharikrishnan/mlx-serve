//! Loaded weight layout for the mistral5 plugin.
const std = @import("std");
const abi = @import("../../abi/plugin.zig");
const mlx = @import("../../mlx/ffi.zig");
const ops = @import("../../mlx/ops.zig");
const reader_mod = @import("../../sdk/bases/reader.zig");
const linear = @import("../../sdk/bases/blocks/linear.zig");
const dsa = @import("../../sdk/blocks/attention/mistral_dsa.zig");
const config = @import("config.zig");

pub const Config = config.Config;
pub const Array = ops.Array;
pub const Linear = linear.Linear;
pub const Owned = reader_mod.Owned;
pub const DsaWeights = dsa.Weights;

pub const Conn = struct {
    read_logit: Array = .{},
    write_logit: Array = .{},
    retention_logit: Array = .{},
};

pub const GdpW = struct {
    q: Linear,
    k: Linear,
    v: Linear,
    o: Linear,
    z: Linear,
    beta: Linear,
    decay: Linear,
    conv_q: Array,
    conv_k: Array,
    conv_v: Array,
    a_log: Array,
    dt_bias: Array,
    o_norm: Array,
};

pub const DenseFfn = struct {
    up: Linear,
    down: Linear,
};

pub const Bank = struct {
    lin: Linear,
    dense: bool = false,
};

pub const MoeW = struct {
    pre_norm: Array,
    reader: Array,
    router_bias: Array,
    gate: Array,
    routed_down: Linear,
    routed_norm: Array,
    routed_up: Linear,
    shared_w1: Linear,
    shared_w2: Linear,
    w1: Bank,
    w2: Bank,
};

pub const BlockW = struct {
    attn_conn: Conn = .{},
    input_norm: Array = .{},
    gdp: ?GdpW = null,
    dsa: ?DsaWeights = null,
    ffn_conn: Conn = .{},
    post_norm: Array = .{},
    dense_ffn: ?DenseFfn = null,
    moe: ?MoeW = null,
    shortcut_reader: Array = .{},
};

pub const Model = struct {
    cfg: Config,
    stream: mlx.mlx_stream,
    dense: bool,
    act: mlx.mlx_dtype,
    embed_dense: bool,
    embed_raw: Array = .{},
    embed_lin: Linear = .{},
    norm: Array,
    readout_logit: Array,
    head: Linear,
    /// Raw checkpoint-layout lm_head (`[vocab, hidden]`) when the head is dense, for `trunk_weight`.
    head_raw: Array = .{},
    layers: []BlockW,
    /// The MTP head, once `HeadHooks.load` found `mtp.*` in the pack.
    mtp_head: ?*anyopaque = null,
    owned: Owned = .{},

    pub fn release(m: *Model) void {
        m.owned.deinit();
        std.heap.c_allocator.free(m.layers);
    }
};
