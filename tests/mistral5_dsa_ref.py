#!/usr/bin/env python3
"""NumPy oracle for mistral_dsa_test.zig; no model weights read.

Mistral reference commit 16916ca8, mistral_large5/nvidia/indexer.py:
q_input_norm (LayerNorm) -> wq_b (4 x 128 query heads), wk -> k_norm (LayerNorm,
128-wide key), weights_proj(hidden) * head_dim^-0.5 * n_heads^-0.5 (raw query
weights, no normalization), score sum_h weight_h * relu(q_h . k), causal top-k.
"""
import numpy as np


def lcg(seed, count):
    state = seed & 0xFFFFFFFF
    vals = []
    for _ in range(count):
        state = (1664525 * state + 1013904223) & 0xFFFFFFFF
        vals.append(np.float32((state >> 8) / 16777216.0 - 0.5))
    return np.array(vals, dtype=np.float32)


def matmul(a, b):
    # Explicit float64 contraction: avoids Accelerate BLAS RuntimeWarnings.
    return np.einsum("ij,jk->ik", a, b)


def fixture(n, topk):
    vals = lcg(2727, n * 4).reshape(n, 4)
    k, v = vals[:, :2].astype(np.float64), vals[:, 2:].astype(np.float64)
    iq = np.array([1], dtype=np.float64)
    ik = (np.arange(n, dtype=np.float64) + 1) / np.float64(n)
    scores = np.maximum(iq[0] * ik, 0)
    picks = np.argpartition(scores, n - min(n, topk))[-min(n, topk):]
    q = np.array([[0.3, -0.7], [-0.5, 0.2]], dtype=np.float64)
    logits = matmul(q, k[picks].T) / np.sqrt(2)
    p = np.exp(logits - np.max(logits, axis=1, keepdims=True))
    out = matmul(p / p.sum(axis=1, keepdims=True), v[picks])
    return out.ravel()


def layer_norm(x, w, b, eps=1e-6):
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def block_fixture():
    """Small projected block: project -> causal top-2 sparse MQA -> output."""
    hidden, heads, hd = 5, 2, 2
    iheads, idim = 4, 4
    rows, topk = 3, 2
    v = lcg(2727, 213).astype(np.float64)
    at = 0

    def take(n, shape):
        nonlocal at
        out = v[at:at + n].reshape(shape)
        at += n
        return out

    x = take(rows * hidden, (rows, hidden))
    wq = take(heads * hd * hidden, (heads * hd, hidden))
    wk = take(hd * hidden, (hd, hidden))
    wv = take(hd * hidden, (hd, hidden))
    wo = take(hidden * heads * hd, (hidden, heads * hd))
    wwq = take(iheads * idim * hidden, (iheads * idim, hidden))
    wwk = take(idim * hidden, (idim, hidden))
    ww = take(iheads * hidden, (iheads, hidden))
    qn_w = take(hidden, (hidden,))
    qn_b = take(hidden, (hidden,))
    kn_w = take(idim, (idim,))
    kn_b = take(idim, (idim,))
    assert at == 213

    q = (x @ wq.T).reshape(rows, heads, hd)
    k = x @ wk.T
    vv = x @ wv.T
    iq = (layer_norm(x, qn_w, qn_b) @ wwq.T).reshape(rows, iheads, idim)
    ik = layer_norm(x @ wwk.T, kn_w, kn_b)
    w = (x @ ww.T) * (1.0 / np.sqrt(idim * iheads))
    scores = np.einsum("qhj,kj->qhk", iq, ik)
    scores = (np.maximum(scores, 0) * w[:, :, None]).sum(axis=1)  # [q, k]
    attended = np.zeros((rows, heads, hd), dtype=np.float64)
    for qr in range(rows):
        vis = np.arange(rows) <= qr
        picked = [kk for kk in range(rows) if vis[kk]]
        if len(picked) > topk:
            order = sorted(picked, key=lambda kk: (scores[qr, kk], kk), reverse=True)
            picked = order[:topk]
        logits = (q[qr, :, None, :] * k[None, picked, :]).sum(-1) / np.sqrt(hd)
        logits = logits.reshape(heads, len(picked))
        p = np.exp(logits - logits.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        attended[qr] = (p[:, :, None] * vv[picked][None, :, :]).sum(axis=1)
    out = attended.reshape(rows, heads * hd) @ wo.T
    return out.ravel(), scores


for n in (17, 2051):
    print(n, ', '.join(f'{x:.10g}' for x in fixture(n, 2048)))
block, _ = block_fixture()
print("block", ', '.join(f'{x:.10g}' for x in block))
