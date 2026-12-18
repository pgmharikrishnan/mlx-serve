# mistral5 plugin (WIP, facts contract for converter)

Owns text-only Mistral 5 / NemoChonk packs (`model_type: "mistral5"`): wide-residual 3-stream trunk of
GDP linear-attention (`M`), NoPE DSA sparse attention (`*`), dense squared-ReLU (`-`) and latent shortcut
MoE (`ME`, `*E`). Vision tensors are dropped by the converter. v1 packs drop MTP too; hybrid v2 packs
(OWNBOARD-2735) carry the single MTP head under `mtp.*` below and enable speculative decoding.
Nano geometry: 44 fused blocks, hidden 3072, 512 experts top-10 latent 768, GDP 24 heads x 64 v / 128 qk x3
Householder, DSA 16q/1kv x256 + 4x128 indexer top-2048, vocab 262144.

## Pack contract (converter: OWNBOARD-2720 -> this plugin)

### Config (`config.json`)
Root, MLX/HF-style names plus Mistral blocks verbatim from `params.json`:
- `model_type: "mistral5"`, `architectures: ["NemoChonkForCausalLM"]`
- `vocab_size`, `hidden_size` (dim), `intermediate_size` (hidden_dim), `num_attention_heads` (n_heads),
  `num_key_value_heads` (n_kv_heads), `head_dim`, `rms_norm_eps` (norm_eps), `rope_theta`,
  `max_position_embeddings`, `tie_word_embeddings: false`, `bos_token_id: 1`, `eos_token_id: [2]`
- `num_hidden_layers` = **number of fused blocks** (44 for Nano), NOT params `n_layers` (72). Layer tensor
  indices `blk` below are sequential 0..num_hidden_layers-1 in `parse_hybrid_pattern` order (`M`/`*` immediately
  followed by `E` fuses into one block; the original sparse checkpoint `layers.<layer_id>` names are renumbered
  to sequential `blk`). Keep parsed `layer_types` of the same 44 entries:
  `linear_attention` (M no E), `full_attention` (* no E), `mlp` (-), `shortcut_moe_gdp` (M E),
  `shortcut_moe_attn` (* E).
- Keep `hybrid_layer_pattern` (72-char original), `gdp`, `moe`, `dsa`, `residual`, `ffn_type`,
  `squared_relu_tanh_clamp_scale`, `unemb_logits_in_fp32` verbatim from `params.json` (drop nothing except the
  vision-only `vision_encoder` config). Keep the `mtp` block verbatim too when the pack carries the MTP head
  (hybrid v2): `n_layers: 1`, `depth: 3`, `norm_strategy: "megatron"`, `is_moe: true`, `shortcut_moe: true`,
  `dsa: {topk, n_heads, head_dim, rope_head_dim: 0, match_nope: true, ssmax_scaling: false, norm_eps, ...}`.
  A v1 pack without `mtp` (and without `mtp.*` tensors) serves trunk-only, MTP off.
- `quantization`: `{"group_size": 64, "bits": 4, "mode": "affine", ...overrides}` where override keys are module
  paths (no `.weight` suffix):
  - `model.embed_tokens`: `{"group_size":64,"bits":8,"mode":"affine"}`
  - `lm_head`: `{"group_size":64,"bits":8,"mode":"affine"}`
  - for every MoE fused block `b`: `model.layers.<b>.moe.experts.w1` and `...w2`:
    `{"group_size":32,"bits":4,"mode":"mxfp4"}`
  (Dense affine projections use the global 4-bit / group-64 affine block; no `quantization_config` copy needed.)
- Hybrid v2 packs (`OWNBOARD-2735`): global `{"group_size":32,"bits":8,"mode":"mxfp8"}` plus 170 per-module
  overrides (112 `mxfp8`, 58 `mxfp4`). The plugin opens one Reader with the global block: SDK
  `computeQuantParams`/`fpParamsFromGeometry` resolves each mxfp8/mxfp4 tensor from its packed weight+scale
  geometry, and scale-less BF16 linears load dense (plain matmul). Only an affine global block (v1 packs with
  mxfp4 expert overrides) needs the secondary mxfp4 Reader. The trunk and `mtp.*` share this path.
- Tokenizer: converter should emit `tokenizer.json` (HF byte-level BPE synthesized from `tekken.json`) and
  `tokenizer_config.json` (special tokens + chat template), plus `generation_config.json` if room. `tekken.json`
  itself is not read by the engine.

### Tensor names (`model.layers.<blk>.` sequential block index)
Quantized dense linears have `.{weight,scales,biases}`: `weight` U32, `scales`/`biases` BF16, MLX affine layout
(4-bit gs64 unless noted). The source `*.qscale_weight` is DROPPED after its scale is folded/dropped (source BF16
weight is already the real weight; qscale is MXFP8-only fake quant). Norms, gate, router_biases, connections,
convs, decay/decay gates, indexer norm weights/biases and logits are dense BF16 unless noted; `router_biases` F32.
A bf16 pack may omit all scales/biases and store dense BF16 weights.

Top-level:
- `model.embed_tokens.{weight,scales,biases}` affine 8-bit gs64 (source `tok_embeddings.weight` [262144,3072])
- `model.norm.weight` BF16 [3072] (source `norm.weight`)
- `lm_head.{weight,scales,biases}` affine 8-bit gs64 (source `output.weight` [262144,3072], untied)
- `model.wide_residual_readout.read_logit` BF16 [3] (source `wide_residual_readout.read_logit`)

Every block:
- `model.layers.<blk>.attention_connection.reader.read_logit` BF16 [3]
- `model.layers.<blk>.attention_connection.writer.write_logit` BF16 [3]
- `model.layers.<blk>.attention_connection.writer.discount.retention_logit` BF16 [3]
- `model.layers.<blk>.ffn_connection.reader.read_logit` BF16 [3]
- `model.layers.<blk>.ffn_connection.writer.write_logit` BF16 [3]
- `model.layers.<blk>.ffn_connection.writer.discount.retention_logit` BF16 [3]
(on mixer-less `-` blocks only the `ffn_connection.*` trio exists.)

Mixer blocks (`M`, `*`, and fused MoE variants):
- `model.layers.<blk>.input_layernorm.weight` BF16 [3072] (source `attention_norm.weight`)

GDP blocks (`M` / `ME`):
- `model.layers.<blk>.self_attn.q_proj` affine4 [3072,3072] (source `attention.wq`)
- `model.layers.<blk>.self_attn.k_proj` affine4 [9216,3072] (source `wk`)
- `model.layers.<blk>.self_attn.v_proj` affine4 [4608,3072] (source `wv`)
- `model.layers.<blk>.self_attn.o_proj` affine4 [3072,1536] (source `wo`)
- `model.layers.<blk>.self_attn.z_proj` affine4 [1536,3072] (source `wo_gate`, output gate)
- `model.layers.<blk>.self_attn.beta_proj` affine4 [72,3072] (source `w_beta`)
- `model.layers.<blk>.self_attn.decay_proj` affine4 [24,3072] (source `w_decay`)
- `model.layers.<blk>.self_attn.q_conv1d.weight` BF16 [3072,4] (source `q_conv1d`)
- `model.layers.<blk>.self_attn.k_conv1d.weight` BF16 [9216,4] (source `k_conv1d`)
- `model.layers.<blk>.self_attn.v_conv1d.weight` BF16 [4608,4] (source `v_conv1d`)
- `model.layers.<blk>.self_attn.decay.A_log` BF16 [24], `...dt_bias` BF16 [24]
- `model.layers.<blk>.self_attn.o_norm.weight` BF16 [1536] (grouped RMSNormGated, 24 groups x 64)

DSA blocks (`*` / `*E`):
- `model.layers.<blk>.self_attn.q_proj` affine4 [4096,3072] (source `wq`)
- `model.layers.<blk>.self_attn.k_proj` affine4 [256,3072] (source `wk`)
- `model.layers.<blk>.self_attn.v_proj` affine4 [256,3072] (source `wv`)
- `model.layers.<blk>.self_attn.o_proj` affine4 [3072,4096] (source `wo`)
- `model.layers.<blk>.self_attn.indexer.q_input_norm.weight` BF16 [3072]
- `model.layers.<blk>.self_attn.indexer.q_input_norm.bias` BF16 [3072]
- `model.layers.<blk>.self_attn.indexer.wq_b` affine4 [512,3072] (source `indexer.wq_b`)
- `model.layers.<blk>.self_attn.indexer.wk` affine4 [128,3072] (source `indexer.wk`)
- `model.layers.<blk>.self_attn.indexer.weights_proj` affine4 [4,3072] (source `indexer.weights_proj`)
- `model.layers.<blk>.self_attn.indexer.k_norm.weight` BF16 [128]
- `model.layers.<blk>.self_attn.indexer.k_norm.bias` BF16 [128]

Dense FFN (`-` blocks):
- `model.layers.<blk>.post_attention_layernorm.weight` BF16 [3072] (source `ffn_norm`)
- `model.layers.<blk>.mlp.up_proj` affine4 [12288,3072] (source `ffn.ffn.w1`)
- `model.layers.<blk>.mlp.down_proj` affine4 [3072,12288] (source `ffn.ffn.w2`)

Shortcut MoE (fused `ME`/`*E` blocks):
- `model.layers.<blk>.post_attention_layernorm.weight` BF16 [3072] (source `ffn_norm`, pre-MoE/shared norm)
- `model.layers.<blk>.shortcut_moe_pre_norm.weight` BF16 [3072] (source `shortcut_moe_pre_norm`)
- `model.layers.<blk>.shortcut_moe_reader.read_logit` BF16 [3]
- `model.layers.<blk>.router_biases` F32 [512] (source `router_biases`, score-space bias)
- `model.layers.<blk>.moe.gate.weight` BF16 [512,3072] (source `gate.weight`; dense, not quantized)
- `model.layers.<blk>.moe.routed_down_proj` affine4 [768,3072] (source `routed_expert_down_proj`)
- `model.layers.<blk>.moe.experts.w1.{weight,scales}` mxfp4: `weight` U32 [512,4096,96] (packed 8 nibbles/word
  little-endian along input 768), `scales` U8 [512,4096,24] (E8M0, one per 32 inputs)
- `model.layers.<blk>.moe.experts.w2.{weight,scales}` mxfp4: `weight` U32 [512,768,512] (input 4096),
  `scales` U8 [512,768,128]
  (source `<src>.experts.E.w1.weight` U8 [4096,384] / `weight_scale` U8 [4096,24], and w2 U8 [768,2048] /
  [768,128]; stack E=0..511, repack byte pairs to U32)
- `model.layers.<blk>.moe.routed_norm.weight` BF16 [768] (source `routed_expert_norm`)
- `model.layers.<blk>.moe.routed_up_proj` affine4 [3072,768] (source `routed_expert_up_proj`)
- `model.layers.<blk>.moe.shared_experts.w1` affine4 [4096,3072] (source `shared_experts.w1`)
- `model.layers.<blk>.moe.shared_experts.w2` affine4 [3072,4096] (source `shared_experts.w2`)

MTP head (hybrid v2 packs; source `mtp_*` -> plugin `mtp.*`, names mirror the trunk block names; single layer 0):
- `mtp.norm_e.weight` BF16 [H] (source `mtp_norm_e.weight`; embed norm)
- `mtp.norm_h.weight` BF16 [H] (source `mtp_norm_h.weight`; trunk hidden norm)
- `mtp.norm.weight` BF16 [H] (source `mtp_norm.weight`; final norm)
- `mtp.linear` mxfp8 g32 [H, 2H] (`weight` U32 e4m3 codes + `scales` U8 E8M0; source `mtp_linear.weight`)
- `mtp.layers.<i>.input_layernorm.weight` BF16 [H] (source `mtp_layers.<i>.attention_norm.weight`)
- `mtp.layers.<i>.post_attention_layernorm.weight` BF16 [H] (source `mtp_layers.<i>.ffn_norm.weight`)
- `mtp.layers.<i>.shortcut_moe_pre_norm.weight` BF16 [H] (source `mtp_layers.<i>.shortcut_moe_pre_norm.weight`)
- `mtp.layers.<i>.self_attn.q_proj` mxfp8 g32 [4096,3072] (source `mtp_layers.<i>.attention.wq`; NoPE DSA MQA)
- `mtp.layers.<i>.self_attn.k_proj` mxfp8 g32 [256,3072] (source `attention.wk`)
- `mtp.layers.<i>.self_attn.v_proj` mxfp8 g32 [256,3072] (source `attention.wv`)
- `mtp.layers.<i>.self_attn.o_proj` mxfp8 g32 [3072,4096] (source `attention.wo`)
- `mtp.layers.<i>.self_attn.indexer.q_input_norm.weight` BF16 [3072]
- `mtp.layers.<i>.self_attn.indexer.q_input_norm.bias` BF16 [3072]
- `mtp.layers.<i>.self_attn.indexer.wq_b` mxfp8 g32 [512,3072] (source `attention.indexer.wq_b`)
- `mtp.layers.<i>.self_attn.indexer.wk` BF16 [128,3072] (source `attention.indexer.wk`; unquantized)
- `mtp.layers.<i>.self_attn.indexer.weights_proj` BF16 [4,3072] (source `attention.indexer.weights_proj`; unquantized)
- `mtp.layers.<i>.self_attn.indexer.k_norm.weight` BF16 [128]
- `mtp.layers.<i>.self_attn.indexer.k_norm.bias` BF16 [128]
- `mtp.layers.<i>.router_biases` F32 [512] (source `mtp_layers.<i>.router_biases`, score-space)
- `mtp.layers.<i>.moe.gate.weight` BF16 [512,3072] (source `mtp_layers.<i>.gate.weight`, dense)
- `mtp.layers.<i>.moe.routed_down_proj` BF16 [768,3072] (source `routed_expert_down_proj.weight`)
- `mtp.layers.<i>.moe.routed_norm.weight` BF16 [768] (source `routed_expert_norm.weight`)
- `mtp.layers.<i>.moe.routed_up_proj` BF16 [3072,768] (source `routed_expert_up_proj.weight`)
- `mtp.layers.<i>.moe.shared_experts.w1` mxfp8 g32 [4096,3072] (source `shared_experts.w1.weight`)
- `mtp.layers.<i>.moe.shared_experts.w2` mxfp8 g32 [3072,4096] (source `shared_experts.w2.weight`)
- `mtp.layers.<i>.moe.experts.w1.{weight,scales}` mxfp4: `weight` U32 [512,4096,96], `scales` U8 [512,4096,24]
- `mtp.layers.<i>.moe.experts.w2.{weight,scales}` mxfp4: `weight` U32 [512,768,512], `scales` U8 [512,768,128]
  (same stacked/repacked layout as trunk experts, bit-exact from `<src>.experts.E.w1/w2`)
  mxfp8 entries store `weight` U32 e4m3 codes and `scales` U8 E8M0 (no biases).
All source `mtp_*` qscale tensors are dropped like every other `*.qscale_weight`. Tiny packs may store dense BF16
(no `.scales`/`.biases`). Source shapes above are Nano; tiny geometry uses trunk `H`, `num_attention_heads`,
`head_dim`, indexer `mtp.dsa.{n_heads,head_dim}`, `moe.expert_hidden_dim`, `moe.expert_latent_dim`, `moe.num_experts`.

Dropped/ignored source tensors: every vision/adapter tensor (`patch_merger.*`, `pre_mm_projector_norm.*`,
`vision_encoder.*`, `vision_language_adapter.*`), in v1 packs every MTP tensor (`mtp_layers.*`, `mtp_linear.*`,
`mtp_norm*`) and any `mtp.*` keys, and all `*.qscale_weight`.

## Forward equations (Mistral reference commit 16916ca8; fallback antirez/ds4 PR #1421)
- Streams `S` are 3 x [T, H], initialized to the embedding repeated 3x. Read:
  `norm(sum_k sigmoid(read_logit_k) * S_k)` (f32 logits/sigmoid, one RMSNorm); write:
  `S_k = (1 - max_forget * sigmoid(-retention_logit_k)) * S_k + (2 * sigmoid(write_logit_k)) * update`
  with `max_forget = residual.wide_residual.retention.max_forget` (0.1). Final logits:
  `norm_readout(sum_k sigmoid(wide_residual_readout.read_logit_k) * S_k)` then `lm_head` (unemb_logits_in_fp32).
- Mixer blocks: branch input = attention_connection.read(streams, input_layernorm); mixer output written via
  attention_connection.write; then (fused MoE) routed branch reads the pre-mixer `streams` through
  `shortcut_moe_reader.read_logit` + `shortcut_moe_pre_norm`, shared experts read the post-mixer streams through
  `ffn_connection.read(streams, post_attention_layernorm)`, and the combined `routed + shared` (with optional
  shortcut_post_norm if present, absent in this pack) is written via `ffn_connection.write`.
- GDP: projections `wq,wk,wv,w_beta,w_decay,wo_gate,wo`; L2 norm q/k with eps 1e-6; causal depthwise conv1d k=4
  on q/k/v (conv history cached per token); per head `alpha_t = exp(-exp(A_log) * softplus(a_t + dt_bias))`
  where `a_t = decay_proj(x)`; `S = alpha_t * S`; 3 Householder delta steps `k_tj = normalized k block j`,
  `beta = sigmoid(beta_tj)`, `u = S k_tj`, `S += beta * (v_tj - u) outer k_tj`; `out_t = S @ normalized(q_t * scale)`
  with `scale = 1/sqrt(128)`; output gate `z = z_proj(x)` through grouped RMSNormGated (24 groups of 64,
  `norm_before_gate=false`, weight `o_norm`), then `o_proj`; cache is the f32 state [24,64,128] + bf16 conv
  history (3 rows) per GDP layer.
- DSA: NoPE full causal MQA, 16 query heads x 256, one K and V head x 256, scale 1/sqrt(256).
  Mistral `mistral_large5/nvidia/indexer.py`: `q_input_norm` (LayerNorm, weight+bias, eps 1e-6) ->
  `wq_b` gives 4 x 128 query heads; `wk(hidden)` -> `k_norm` (LayerNorm, weight+bias, eps 1e-6) gives
  one 128-wide key; `weights_proj(hidden)` gives four raw **query** weights, scaled by 1/sqrt(128 * 4),
  without normalization. The reference indexer score is
  `sum_h weights[q,h] * relu(dot(index_q[q,h], index_k[k]))`; mask future keys to -inf and pick the
  top 2048 per query (ties deterministic in tiny fixtures). Standard attention softmax then uses the
  selected keys; when context <= 2048 it equals dense causal attention. Cache each token's 256-wide K,
  256-wide V and 128-wide indexer K as separate contiguous bf16 rows (1280 bytes/token/layer; no FP8
  scales). Compute in bf16/f32 without FP8 emulation for v1, including when fp8_indexer and
  fp8_kv_cache are set; this differs numerically from the reference's FP8 cache.
- Dense FFN: squared-ReLU with tanh clamp scale 16: `w1` up projection `[12288,3072]`, `w2` down
  `[3072,12288]`; activation `relu(v)^2` where `v = 16 * tanh(x/16)` if clamp scale > 0 else `v = x`.
- Shortcut MoE: routed input = `shortcut_moe_pre_norm(shortcut_read(streams))`; router logits = `gate.weight @ x`
  in FP32, top-k on `logits + router_biases` (score-space, F32), weights = `sigmoid(unbiased logits)` gathered,
  normalized over top-k (top_k>1), then `* routed_scale` (3.16); latent: `routed_down_proj` -> experts over
  latent 768 (`w1` -> relu2 tanh clamp 16 -> `w2`) -> sum weighted -> `routed_norm` (RMSNorm 768) ->
  `routed_up_proj`; shared expert: `shared_experts.w1` -> relu2 clamp -> `shared_experts.w2` on shared input;
  `moe_out = routed + shared`; `ffn_connection.write(streams, moe_out)`.
- MTP head (reference `Mistral5-NemoChonk-Preview` 16916ca8 `nvidia/mtp.py`, `moe.py`, `sparse_mqa.py`,
  `indexer.py`; no wide residual, single residual stream, one decoder layer repeated per draft depth): tokens
  `ids [rows]` + trunk hidden `h [rows,H]` = the final readout-normed hidden the trunk `lm_head` reads.
  `e = rmsnorm(embed(ids), mtp.norm_e, eps)`; `hh = rmsnorm(h, mtp.norm_h, eps)`;
  `x = mtp.linear @ concat([e, hh], -1)` (`[e, hh]` order). One MTP block: `shortcut_in = x`;
  `a = rmsnorm(x, input_layernorm, eps)`; `attn = DSA(a)` (same NoPE MQA/Indexer equations as a trunk DSA block,
  using trunk `num_attention_heads`/`head_dim`/`num_key_value_heads` and the `mtp.dsa` indexer geometry/topk/eps;
  fp8 emulation omitted per ruling); `residual = x + attn`; `f = rmsnorm(residual, post_attention_layernorm, eps)`;
  `routed_in = rmsnorm(shortcut_in, shortcut_moe_pre_norm, eps)`; latent shortcut MoE as above with
  `gate.weight @ routed_in`, `router_biases`, latent down/experts up/norm, `routed + shared` (shared experts read
  `f`); `y = rmsnorm(residual + moe, mtp.norm, eps)`. `out.hidden = y`; the engine projects `y` with the shared
  trunk `lm_head` (no soft cap). The head's KV cache is one layer holding `k [head_dim] | index_k [index_dim]` and
  `v [head_dim]` per row; history rows are `(token t+1, hidden t)` at cache position t, and each chained draft depth
  feeds the previous `y` as `hidden` with the drafted token id.

## Oracle and tests
- `tests/mistral5_ref.py`: pure Numeric/NumPy or torch-free tiny reference (seed random weights, deterministic)
  for tiny geometry; `src/plugins/mistral5/proof_test.zig` builds a tiny pack with `sdk.testing.tensors` and
  compares all logits. Fixture config in `src/fixtures/model-configs/mistral5-nano.json` (or tiny geometry).
- `tests/mistral5_ref.py` also models the MTP head (history + chained draft steps) on the seeded tiny fixture
  (`mtp` config block + `mtp.*` tensors; expected hidden/logits in `mtp_logits.json`).
- Parse tests: claims `mistral5`; accepts optional `mtp` block (sets `SpecFacts`: layout in_checkpoint, default
  depth `mtp.depth`, `head_reads_final_norm`) when the head tensors are present; refuses vision or unsupported
  quant/layout/geometry by name.
- Real pack gate: `/Volumes/MLX-Models/staging/ownboard-2719/mistralai/NemoChonk-Nano-95B-A7B-Preview` source
  weights; converted pack from OWNBOARD-2720. No real :11299 load until orchestrator grants exclusive window.
