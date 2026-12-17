#!/usr/bin/env python3
"""CPU float32 Mistral 5 oracle; `generate DIR` writes a tiny BF16 pack, trunk logits and MTP draft logits.

Usage: python3 -I tests/mistral5_ref.py generate DIR
       python3 -I tests/mistral5_ref.py forward DIR 1,2,3
Requires numpy. Pack supports dense BF16/F32, MLX affine and MXFP4 weights.
FP8 cache quantization is deliberately omitted.
MTP reference: Mistral5-NemoChonk-Preview 16916ca8 `nvidia/{mtp,moe,sparse_mqa,indexer}.py`
(megatron norm_e/norm_h, one DSA + latent shortcut-MoE layer repeated per draft depth, shared lm_head).
"""
import json
import math
import struct
import sys
from pathlib import Path
import numpy as np


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


def rms(x, weight, eps):
    return x * (1 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * weight


def layernorm(x, weight, bias, eps):
    x = x - x.mean(axis=-1, keepdims=True)
    return rms(x, weight, eps) + bias


def read_pack(path):
    weights = {}
    for file in sorted(path.glob('*.safetensors')):
        with file.open('rb') as f:
            n = struct.unpack('<Q', f.read(8))[0]
            header = json.loads(f.read(n))
            start = 8 + n
            for name, spec in header.items():
                if name == '__metadata__':
                    continue
                lo, hi = spec['data_offsets']
                f.seek(start + lo)
                raw = f.read(hi - lo)
                dtype = spec['dtype']
                if dtype == 'BF16':
                    a = (np.frombuffer(raw, '<u2').astype(np.uint32) << 16).view(np.float32)
                else:
                    a = np.frombuffer(raw, {'F32': '<f4', 'U32': '<u4', 'U8': 'u1'}[dtype])
                weights[name] = a.reshape(spec['shape'])
    return json.loads((path / 'config.json').read_text()), weights


def weight(w, name, config):
    a = w[name + '.weight']
    if a.dtype != np.uint32:
        return a
    q = config['quantization'].get(name, config['quantization'])
    bits, group = q['bits'], q['group_size']
    shifts = np.arange(0, 32, bits, dtype=np.uint32)
    values = ((a[..., None] >> shifts) & ((1 << bits) - 1)).reshape(*a.shape[:-1], -1)
    scales = w[name + '.scales'].astype(np.float32)
    if q['mode'] == 'mxfp4':
        table = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], np.float32)
        values = table[values]
        scales = np.exp2(scales - 127)
        return values * np.repeat(scales, group, axis=-1)
    return values.astype(np.float32) * np.repeat(scales, group, axis=-1) + np.repeat(w[name + '.biases'], group, axis=-1)


class Model:
    def __init__(self, config, weights):
        self.c, self.w = config, weights
        self.eps = config['rms_norm_eps']
        self.selection_margins = []

    def lin(self, x, name):
        return x @ weight(self.w, name, self.c).swapaxes(-1, -2)

    def read(self, streams, prefix, norm):
        x = np.sum(streams * sigmoid(self.w[prefix + '.read_logit'])[:, None, None], axis=0)
        return rms(x, self.w[norm + '.weight'], self.eps)

    def write(self, streams, prefix, update):
        retain = 1 - self.c['residual']['wide_residual']['retention']['max_forget'] * sigmoid(-self.w[prefix + '.discount.retention_logit'])
        factor = 2 * sigmoid(self.w[prefix + '.write_logit'])
        return streams * retain[:, None, None] + update[None] * factor[:, None, None]

    def act(self, x):
        scale = self.c['squared_relu_tanh_clamp_scale']
        if scale:
            x = scale * np.tanh(x / scale)
        return np.maximum(x, 0) ** 2

    def gdp(self, x, p):
        cfg = self.c['gdp']
        h, dk, dv, steps = cfg['n_qk_heads'], cfg['qk_head_dim'], cfg['v_head_dim'], cfg['num_householder']
        if h != cfg['n_v_heads']:
            raise ValueError('GDP unequal head counts unsupported')
        def conv(proj):
            v = self.lin(x, p + '.' + proj + '_proj')
            kernel = self.w[p + '.' + proj + '_conv1d.weight']
            padded = np.pad(v, ((kernel.shape[1] - 1, 0), (0, 0)))
            y = sum(padded[i:i + len(x)] * kernel[:, i] for i in range(kernel.shape[1]))
            return y * sigmoid(y)
        q = conv('q').reshape(-1, h, dk)
        k = conv('k').reshape(-1, h, steps, dk)
        v = conv('v').reshape(-1, h, steps, dv)
        q /= np.sqrt(np.sum(q*q, axis=-1, keepdims=True) + 1e-6)
        k /= np.sqrt(np.sum(k*k, axis=-1, keepdims=True) + 1e-6)
        beta = sigmoid(self.lin(x, p + '.beta_proj').reshape(-1, h, steps))
        decay = self.lin(x, p + '.decay_proj') + self.w[p + '.decay.dt_bias']
        alpha = np.exp(-np.exp(self.w[p + '.decay.A_log']) * np.logaddexp(0, decay))
        state = np.zeros((h, dv, dk), np.float32)
        out = []
        for t in range(len(x)):
            state *= alpha[t, :, None, None]
            for j in range(steps):
                kj = k[t, :, j]
                error = v[t, :, j] - np.einsum('hvd,hd->hv', state, kj)
                state += beta[t, :, j, None, None] * error[:, :, None] * kj[:, None, :]
            out.append(np.einsum('hvd,hd->hv', state, q[t]) / math.sqrt(dk))
        out = np.asarray(out)
        z = self.lin(x, p + '.z_proj').reshape(-1, h, dv)
        out = out * z * sigmoid(z)
        out = rms(out, self.w[p + '.o_norm.weight'].reshape(h, dv), self.eps)
        return self.lin(out.reshape(len(x), -1), p + '.o_proj')

    def dsa_project(self, x, p, ic, heads, dim):
        idx = p + '.indexer'
        q = self.lin(x, p + '.q_proj').reshape(-1, heads, dim)
        k, v = self.lin(x, p + '.k_proj'), self.lin(x, p + '.v_proj')
        iq = self.lin(layernorm(x, self.w[idx + '.q_input_norm.weight'], self.w[idx + '.q_input_norm.bias'], ic['norm_eps']), idx + '.wq_b').reshape(len(x), ic['n_heads'], ic['head_dim'])
        ik = self.lin(x, idx + '.wk')
        ik = layernorm(ik, self.w[idx + '.k_norm.weight'], self.w[idx + '.k_norm.bias'], ic['norm_eps'])
        iw = self.lin(x, idx + '.weights_proj') / math.sqrt(ic['head_dim'] * ic['n_heads'])
        return q, k, v, iq, ik, iw

    def dsa_attend(self, q, k, v, iq, ik, iw, cache, p, ic, dim):
        ck, cv, cik = cache
        result = []
        for t in range(len(q)):
            vk = np.concatenate(ck + [k[:t+1]], axis=0)
            vv = np.concatenate(cv + [v[:t+1]], axis=0)
            vik = np.concatenate(cik + [ik[:t+1]], axis=0)
            score = np.sum(np.maximum(iq[t] @ vik.T, 0) * iw[t, :, None], axis=0)
            count = min(ic['topk'], len(score))
            order = np.argsort(-score, kind='stable')
            if count < len(score):
                self.selection_margins.append(float(score[order[count-1]] - score[order[count]]))
            selected = order[:count]
            attn = q[t] @ vk[selected].T / math.sqrt(dim)
            attn = np.exp(attn - np.max(attn, axis=-1, keepdims=True))
            attn /= attn.sum(axis=-1, keepdims=True)
            result.append((attn @ vv[selected]).reshape(-1))
        ck.append(k)
        cv.append(v)
        cik.append(ik)
        return self.lin(np.asarray(result), p + '.o_proj')

    def dsa(self, x, p):
        c = self.c
        ic = c['dsa']
        heads, dim = c['num_attention_heads'], c['head_dim']
        q, k, v, iq, ik, iw = self.dsa_project(x, p, ic, heads, dim)
        return self.dsa_attend(q, k, v, iq, ik, iw, ([], [], []), p, ic, dim)

    def moe(self, routed, shared, p):
        cfg = self.c['moe']
        scores = sigmoid(self.lin(routed, p + '.gate'))
        keys = scores + self.w[p.rsplit('.moe', 1)[0] + '.router_biases']
        order = np.argsort(-keys, axis=-1, kind='stable')
        n = cfg['num_experts_per_tok']
        if n < keys.shape[-1]:
            self.selection_margins.extend((np.take_along_axis(keys, order[:, n-1:n], axis=-1) - np.take_along_axis(keys, order[:, n:n+1], axis=-1)).ravel().tolist())
        ids = order[:, :n]
        gates = np.take_along_axis(scores, ids, axis=-1)
        gates = gates / gates.sum(axis=-1, keepdims=True) * cfg['routed_scale']
        latent = self.lin(routed, p + '.routed_down_proj')
        w1, w2 = weight(self.w, p + '.experts.w1', self.c), weight(self.w, p + '.experts.w2', self.c)
        out = np.zeros_like(latent)
        for t in range(len(latent)):
            for j, expert in enumerate(ids[t]):
                out[t] += gates[t, j] * (w2[expert] @ self.act(w1[expert] @ latent[t]))
        out = self.lin(rms(out, self.w[p + '.routed_norm.weight'], self.eps), p + '.routed_up_proj')
        return out + self.lin(self.act(self.lin(shared, p + '.shared_experts.w1')), p + '.shared_experts.w2')

    def trunk(self, tokens):
        c, w = self.c, self.w
        embedding = weight(w, 'model.embed_tokens', c)[tokens]
        streams = np.repeat(embedding[None], c['residual']['wide_residual']['num_residuals'], axis=0)
        for i, typ in enumerate(c['layer_types']):
            p = f'model.layers.{i}'
            before = streams.copy()
            if typ != 'mlp':
                x = self.read(streams, p + '.attention_connection.reader', p + '.input_layernorm')
                y = self.gdp(x, p + '.self_attn') if typ in ('linear_attention', 'shortcut_moe_gdp') else self.dsa(x, p + '.self_attn')
                streams = self.write(streams, p + '.attention_connection.writer', y)
            shared = self.read(streams, p + '.ffn_connection.reader', p + '.post_attention_layernorm') if typ in ('mlp', 'shortcut_moe_gdp', 'shortcut_moe_attn') else None
            if typ == 'mlp':
                y = self.lin(self.act(self.lin(shared, p + '.mlp.up_proj')), p + '.mlp.down_proj')
            elif typ.startswith('shortcut_moe'):
                routed = self.read(before, p + '.shortcut_moe_reader', p + '.shortcut_moe_pre_norm')
                y = self.moe(routed, shared, p + '.moe')
            else:
                continue
            streams = self.write(streams, p + '.ffn_connection.writer', y)
        x = self.read(streams, 'model.wide_residual_readout', 'model.norm')
        return x, self.lin(x, 'lm_head')

    def forward(self, tokens):
        return self.trunk(tokens)[1]


class Mtp:
    """NemoChonk MTP head: megatron norm_e/norm_h, one DSA + latent shortcut-MoE layer, shared embed/lm_head."""

    def __init__(self, model):
        self.m = model
        self.c = model.c
        self.eps = model.eps
        mtp = self.c['mtp']
        if mtp.get('norm_strategy', 'eagle') != 'megatron':
            raise ValueError('MTP oracle implements norm_strategy=megatron')
        if not mtp.get('is_moe') or not mtp.get('shortcut_moe') or int(mtp['n_layers']) != 1:
            raise ValueError('MTP oracle implements one shortcut-MoE layer')
        d = mtp['dsa']
        if int(d.get('rope_head_dim', 0)) != 0:
            raise ValueError('MTP oracle implements NoPE DSA')
        self.ic = {'topk': int(d['topk']), 'n_heads': int(d['n_heads']), 'head_dim': int(d['head_dim']), 'norm_eps': float(d.get('norm_eps', 1e-6))}
        self.p = 'mtp.layers.0'
        self.cache = ([], [], [])

    def step(self, ids, hidden, want_logits=True):
        m, w, c = self.m, self.m.w, self.c
        p = self.p
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        hidden = np.asarray(hidden, dtype=np.float32).reshape(len(ids), c['hidden_size'])
        e = rms(weight(w, 'model.embed_tokens', c)[ids], w['mtp.norm_e.weight'], self.eps)
        h = rms(hidden, w['mtp.norm_h.weight'], self.eps)
        x = m.lin(np.concatenate([e, h], axis=-1), 'mtp.linear')
        a = rms(x, w[p + '.input_layernorm.weight'], self.eps)
        q, k, v, iq, ik, iw = m.dsa_project(a, p + '.self_attn', self.ic, c['num_attention_heads'], c['head_dim'])
        attn = m.dsa_attend(q, k, v, iq, ik, iw, self.cache, p + '.self_attn', self.ic, c['head_dim'])
        residual = x + attn
        f = rms(residual, w[p + '.post_attention_layernorm.weight'], self.eps)
        routed_in = rms(x, w[p + '.shortcut_moe_pre_norm.weight'], self.eps)
        moe = m.moe(routed_in, f, p + '.moe')
        y = rms(residual + moe, w['mtp.norm.weight'], self.eps)
        logits = m.lin(y, 'lm_head') if want_logits else None
        return y, logits


def generate(path):
    path.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(2725)
    h, vocab, heads, dk, dv, ffn, latent, experts = 8, 16, 2, 4, 3, 12, 4, 4
    cfg = {'model_type': 'mistral5', 'architectures': ['NemoChonkForCausalLM'],
           'vocab_size': vocab, 'hidden_size': h, 'intermediate_size': ffn,
           'rope_theta': 10000, 'max_position_embeddings': 64, 'tie_word_embeddings': False,
           'bos_token_id': 1, 'eos_token_id': [2], 'ffn_type': 'relu2', 'unemb_logits_in_fp32': True,
           'num_hidden_layers': 4, 'num_attention_heads': heads, 'num_key_value_heads': 1,
           'head_dim': dk, 'rms_norm_eps': 1e-6, 'layer_types': ['linear_attention', 'full_attention', 'mlp', 'shortcut_moe_gdp'],
           'hybrid_layer_pattern': 'M*-ME', 'squared_relu_tanh_clamp_scale': 16,
           'gdp': {'n_qk_heads': heads, 'n_v_heads': heads, 'qk_head_dim': dk, 'v_head_dim': dv, 'conv_kernel_size': 4, 'num_householder': 3},
           'dsa': {'n_heads': heads, 'head_dim': dk, 'topk': 2, 'norm_eps': 1e-6, 'fp8_indexer': True, 'fp8_kv_cache': True},
           'moe': {'num_experts': experts, 'num_experts_per_tok': 2, 'routed_scale': 3.16, 'expert_hidden_dim': ffn, 'expert_latent_dim': latent, 'router_bias_space': 'score'},
           'residual': {'wide_residual': {'num_residuals': 3, 'retention': {'max_forget': .1}}},
           'mtp': {'n_layers': 1, 'depth': 3, 'ragged_attention': None, 'target_activation_layers': '-1',
                   'norm_strategy': 'megatron', 'dspark': None, 'is_moe': True, 'nope': 'nope', 'shortcut_moe': True,
                   # topk >= history(4) + depth(3) keys: dense causal path, no tiny-fixture top-k ties.
                   'dsa': {'topk': 8, 'n_heads': heads, 'head_dim': dk, 'rope_head_dim': 0, 'match_nope': True,
                           'ssmax_scaling': False, 'norm_eps': 1e-6, 'fp8_indexer': True, 'fp8_kv_cache': False}}}
    w = {}
    def rand(name, shape, scale=.2):
        w[name] = (rng.standard_normal(shape) * scale).astype(np.float32)
    def norm(name, n):
        w[name + '.weight'] = (1 + rng.standard_normal(n) * .05).astype(np.float32)
    def linear(name, out, inp):
        rand(name + '.weight', (out, inp))
    def connection(p):
        rand(p + '.reader.read_logit', (3,))
        rand(p + '.writer.write_logit', (3,))
        rand(p + '.writer.discount.retention_logit', (3,))
    linear('model.embed_tokens', vocab, h)
    linear('lm_head', vocab, h)
    norm('model.norm', h)
    rand('model.wide_residual_readout.read_logit', (3,))
    for i, typ in enumerate(cfg['layer_types']):
        p = f'model.layers.{i}'
        if typ != 'mlp':
            connection(p + '.attention_connection')
            norm(p + '.input_layernorm', h)
            a = p + '.self_attn'
            if typ in ('linear_attention', 'shortcut_moe_gdp'):
                for name, n in [('q', heads*dk), ('k', heads*3*dk), ('v', heads*3*dv)]:
                    linear(a + '.' + name + '_proj', n, h)
                    rand(a + '.' + name + '_conv1d.weight', (n, 4))
                for name, n in [('z', heads*dv), ('beta', heads*3), ('decay', heads)]:
                    linear(a + '.' + name + '_proj', n, h)
                linear(a + '.o_proj', h, heads*dv)
                norm(a + '.o_norm', heads*dv)
                rand(a + '.decay.A_log', (heads,))
                rand(a + '.decay.dt_bias', (heads,))
            else:
                for name, n in [('q', heads*dk), ('k', dk), ('v', dk)]:
                    linear(a + '.' + name + '_proj', n, h)
                linear(a + '.o_proj', h, heads*dk)
                z = a + '.indexer'
                norm(z + '.q_input_norm', h)
                rand(z + '.q_input_norm.bias', (h,))
                norm(z + '.k_norm', dk)
                rand(z + '.k_norm.bias', (dk,))
                linear(z + '.wq_b', heads*dk, h)
                linear(z + '.wk', dk, h)
                linear(z + '.weights_proj', heads, h)
        if typ in ('mlp', 'shortcut_moe_gdp', 'shortcut_moe_attn'):
            connection(p + '.ffn_connection')
            norm(p + '.post_attention_layernorm', h)
            if typ == 'mlp':
                linear(p + '.mlp.up_proj', ffn, h)
                linear(p + '.mlp.down_proj', h, ffn)
            else:
                norm(p + '.shortcut_moe_pre_norm', h)
                rand(p + '.shortcut_moe_reader.read_logit', (3,))
                rand(p + '.router_biases', (experts,), .03)
                m = p + '.moe'
                linear(m + '.gate', experts, h)
                linear(m + '.routed_down_proj', latent, h)
                rand(m + '.experts.w1.weight', (experts, ffn, latent))
                rand(m + '.experts.w2.weight', (experts, latent, ffn))
                norm(m + '.routed_norm', latent)
                linear(m + '.routed_up_proj', h, latent)
                linear(m + '.shared_experts.w1', ffn, h)
                linear(m + '.shared_experts.w2', h, ffn)
    # MTP head (hybrid v2 `mtp.*` contract names; same tiny trunk geometry, one DSA + shortcut-MoE layer).
    norm('mtp.norm_e', h)
    norm('mtp.norm_h', h)
    norm('mtp.norm', h)
    linear('mtp.linear', h, 2 * h)
    mp = 'mtp.layers.0'
    norm(mp + '.input_layernorm', h)
    norm(mp + '.post_attention_layernorm', h)
    norm(mp + '.shortcut_moe_pre_norm', h)
    ma = mp + '.self_attn'
    for name, n in [('q', heads * dk), ('k', dk), ('v', dk)]:
        linear(ma + '.' + name + '_proj', n, h)
    linear(ma + '.o_proj', h, heads * dk)
    mz = ma + '.indexer'
    norm(mz + '.q_input_norm', h)
    rand(mz + '.q_input_norm.bias', (h,))
    norm(mz + '.k_norm', dk)
    rand(mz + '.k_norm.bias', (dk,))
    linear(mz + '.wq_b', heads * dk, h)
    linear(mz + '.wk', dk, h)
    linear(mz + '.weights_proj', heads, h)
    rand(mp + '.router_biases', (experts,), .03)
    mm = mp + '.moe'
    linear(mm + '.gate', experts, h)
    linear(mm + '.routed_down_proj', latent, h)
    rand(mm + '.experts.w1.weight', (experts, ffn, latent))
    rand(mm + '.experts.w2.weight', (experts, latent, ffn))
    norm(mm + '.routed_norm', latent)
    linear(mm + '.routed_up_proj', h, latent)
    linear(mm + '.shared_experts.w1', ffn, h)
    linear(mm + '.shared_experts.w2', h, ffn)
    # Ship tensors: round to BF16, except the F32 router biases.
    header, chunks, offset = {}, [], 0
    for name, a in sorted(w.items()):
        if name.endswith('.router_biases'):
            dtype, raw = 'F32', a.astype('<f4').tobytes()
        else:
            bits = a.view(np.uint32)
            rounded = ((bits + 0x7fff + ((bits >> 16) & 1)) >> 16).astype('<u2')
            dtype, raw = 'BF16', rounded.tobytes()
        header[name] = {'dtype': dtype, 'shape': list(a.shape), 'data_offsets': [offset, offset + len(raw)]}
        chunks.append(raw)
        offset += len(raw)
    encoded = json.dumps(header, separators=(',', ':')).encode()
    encoded += b' ' * (-len(encoded) % 8)
    (path / 'model.safetensors').write_bytes(struct.pack('<Q', len(encoded)) + encoded + b''.join(chunks))
    (path / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')
    cfg, w = read_pack(path)
    tokens = [1, 7, 3, 11, 5]
    model = Model(cfg, w)
    hidden, logits = model.trunk(tokens)
    assert min(model.selection_margins) > 1e-7, model.selection_margins
    print('minimum selection margin', min(model.selection_margins))
    (path / 'logits.json').write_text(json.dumps({'tokens': tokens, 'shape': list(logits.shape), 'logits': logits.tolist()}, indent=2) + '\n')
    print('shape', logits.shape)
    # MTP scenario: history rows pair token t+1 with trunk hidden t; then chain `depth` draft steps.
    head = Mtp(model)
    history_ids = tokens[1:]
    history_hidden, _ = head.step(history_ids, hidden[:-1], want_logits=False)
    t1 = int(np.argmax(logits[-1]))
    steps = []
    cur_id, cur_hidden = t1, hidden[-1:]
    for _ in range(int(cfg['mtp']['depth'])):
        out_hidden, out_logits = head.step([cur_id], cur_hidden)
        nxt = int(np.argmax(out_logits[0]))
        steps.append({'id': cur_id, 'argmax': nxt, 'hidden': out_hidden.tolist(), 'logits': out_logits.tolist()})
        cur_id, cur_hidden = nxt, out_hidden
    assert min(model.selection_margins) > 1e-7, model.selection_margins
    print('minimum selection margin with MTP', min(model.selection_margins))
    (path / 'mtp_logits.json').write_text(json.dumps({
        'tokens': tokens,
        'history_ids': history_ids,
        'history_hidden': history_hidden.tolist(),
        't1': t1,
        'steps': steps,
        'drafts': [s['argmax'] for s in steps],
    }, indent=2) + '\n')


if __name__ == '__main__':
    if len(sys.argv) == 3 and sys.argv[1] == 'generate':
        generate(Path(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == 'forward':
        config, weights = read_pack(Path(sys.argv[2]))
        print(json.dumps(Model(config, weights).forward([int(x) for x in sys.argv[3].split(',')]).tolist()))
    else:
        raise SystemExit(__doc__)
