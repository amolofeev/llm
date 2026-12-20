"""Простейший LLM (байтовый GPT) на чистом numpy.

Как и perceptron.py в MLP: без фреймворков и autograd — только numpy,
ручной forward и backward.
"""
import math

import numpy as np


def encode(text: str) -> np.ndarray:
    """Текст -> байты UTF-8 (vocab_size = 256)."""
    return np.frombuffer(text.encode('utf-8'), dtype=np.uint8).astype(np.int64)


def decode(tokens) -> str:
    """Байты -> текст (битые последовательности в начале обучения заменяются)."""
    return bytes(int(t) for t in tokens).decode('utf-8', errors='replace')


class LLM:
    model: dict[str, np.ndarray]

    def __init__(self, vocab_size: int = 256, ctx_len: int = 64, d_model: int = 64,
                 n_heads: int = 4, n_layers: int = 2, d_ff: int | None = None,
                 seed: int = 0):
        self.vocab_size = vocab_size
        self.ctx_len = ctx_len
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.d_ff = d_ff or 4 * d_model

        rng = np.random.default_rng(seed)
        p = {}

        def normal(name, shape, std=0.02):
            p[name] = rng.normal(0, std, shape)

        def zeros(name, shape):
            p[name] = np.zeros(shape)

        def linear(name, n_in, n_out, std=0.02):
            normal(name + '_w', (n_in, n_out), std)
            zeros(name + '_b', (n_out,))

        normal('tok', (vocab_size, d_model))
        normal('pos', (ctx_len, d_model))

        for i in range(n_layers):
            zeros(f'l{i}_ln1_g', (d_model,))
            zeros(f'l{i}_ln1_b', (d_model,))
            p[f'l{i}_ln1_g'][:] = 1.0
            linear(f'l{i}_q', d_model, d_model)
            linear(f'l{i}_k', d_model, d_model)
            linear(f'l{i}_v', d_model, d_model)
            linear(f'l{i}_o', d_model, d_model, 0.02 / np.sqrt(2 * n_layers))
            zeros(f'l{i}_ln2_g', (d_model,))
            zeros(f'l{i}_ln2_b', (d_model,))
            p[f'l{i}_ln2_g'][:] = 1.0
            linear(f'l{i}_up', d_model, self.d_ff)
            linear(f'l{i}_down', self.d_ff, d_model, 0.02 / np.sqrt(2 * n_layers))

        zeros('lnf_g', (d_model,))
        zeros('lnf_b', (d_model,))
        p['lnf_g'][:] = 1.0
        linear('head', d_model, vocab_size)

        self.model = p
        self.m = {k: np.zeros_like(v) for k, v in p.items()}
        self.v = {k: np.zeros_like(v) for k, v in p.items()}
        self.t = 0

    def __repr__(self):
        n = sum(v.size for v in self.model.values())
        return (f'LLM(vocab={self.vocab_size}, ctx={self.ctx_len}, d_model={self.d_model}, '
                f'heads={self.n_heads}, layers={self.n_layers}, d_ff={self.d_ff}, '
                f'params={n})')

    # ---------- forward ----------

    @staticmethod
    def _ln_fwd(x, g, b, eps=1e-5):
        mu = x.mean(axis=-1, keepdims=True)
        xc = x - mu
        var = (xc ** 2).mean(axis=-1, keepdims=True)
        inv = 1.0 / np.sqrt(var + eps)
        xhat = xc * inv
        return xhat * g + b, (xhat, inv)

    def _linear_fwd(self, x, name):
        return x @ self.model[name + '_w'] + self.model[name + '_b']

    def forward(self, idx):
        """idx: (B, T) -> logits (B, T, V) и cache для backward."""
        p = self.model
        B, T = idx.shape
        D, H = self.d_model, self.n_heads
        hd = D // H

        x = p['tok'][idx] + p['pos'][:T]
        mask = np.triu(np.ones((T, T), dtype=bool), 1)
        cache = {'idx': idx, 'layers': []}

        for i in range(self.n_layers):
            c = {}
            x1, c['ln1'] = self._ln_fwd(x, p[f'l{i}_ln1_g'], p[f'l{i}_ln1_b'])
            q = self._linear_fwd(x1, f'l{i}_q').reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            k = self._linear_fwd(x1, f'l{i}_k').reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            v = self._linear_fwd(x1, f'l{i}_v').reshape(B, T, H, hd).transpose(0, 2, 1, 3)

            scores = q @ k.transpose(0, 1, 3, 2) / np.sqrt(hd)
            scores = np.where(mask, -np.inf, scores)
            scores = scores - scores.max(axis=-1, keepdims=True)
            w = np.exp(scores)
            probs = w / w.sum(axis=-1, keepdims=True)
            att = (probs @ v).transpose(0, 2, 1, 3).reshape(B, T, D)
            a_out = self._linear_fwd(att, f'l{i}_o')

            x_mid = x + a_out
            x2, c['ln2'] = self._ln_fwd(x_mid, p[f'l{i}_ln2_g'], p[f'l{i}_ln2_b'])
            h1 = self._linear_fwd(x2, f'l{i}_up')
            h = np.maximum(0, h1)
            m_out = self._linear_fwd(h, f'l{i}_down')
            x = x_mid + m_out

            c.update(x1=x1, q=q, k=k, v=v, probs=probs, att=att,
                     x_mid=x_mid, x2=x2, h1=h1, h=h)
            cache['layers'].append(c)

        xf, cache['lnf'] = self._ln_fwd(x, p['lnf_g'], p['lnf_b'])
        logits = self._linear_fwd(xf, 'head')
        cache['xf'] = xf
        return logits, cache

    # ---------- backward ----------

    def _ln_bwd(self, dy, cache, g, name, grads):
        xhat, inv = cache
        grads[name + '_g'] = (dy * xhat).sum(axis=(0, 1))
        grads[name + '_b'] = dy.sum(axis=(0, 1))
        dxhat = dy * g
        return inv * (dxhat - dxhat.mean(axis=-1, keepdims=True)
                      - xhat * (dxhat * xhat).mean(axis=-1, keepdims=True))

    def _linear_bwd(self, dy, x, name, grads):
        w = self.model[name + '_w']
        x2 = x.reshape(-1, x.shape[-1])
        dy2 = dy.reshape(-1, dy.shape[-1])
        grads[name + '_w'] = x2.T @ dy2
        grads[name + '_b'] = dy2.sum(axis=0)
        return dy @ w.T

    def backward(self, idx, targets):
        """Кросс-энтропия по предсказанию следующего байта + ручной backprop."""
        p = self.model
        D, H = self.d_model, self.n_heads
        hd = D // H

        logits, c = self.forward(idx)
        B, T, V = logits.shape
        N = B * T

        # softmax + cross-entropy
        z = logits.reshape(N, V)
        z = z - z.max(axis=1, keepdims=True)
        prob = np.exp(z)
        prob /= prob.sum(axis=1, keepdims=True)
        t = targets.reshape(N)
        loss = float(-np.mean(np.log(prob[np.arange(N), t] + 1e-12)))

        dz = prob
        dz[np.arange(N), t] -= 1.0
        dz /= N

        grads = {}
        dxf = self._linear_bwd(dz.reshape(B, T, V), c['xf'], 'head', grads)
        dx = self._ln_bwd(dxf, c['lnf'], p['lnf_g'], 'lnf', grads)

        for i in range(self.n_layers - 1, -1, -1):
            lc = c['layers'][i]

            # x = x_mid + down(relu(up(ln2(x_mid))))
            d_h = self._linear_bwd(dx, lc['h'], f'l{i}_down', grads)
            d_h1 = d_h * (lc['h1'] > 0)
            d_x2 = self._linear_bwd(d_h1, lc['x2'], f'l{i}_up', grads)
            d_xmid = dx + self._ln_bwd(d_x2, lc['ln2'], p[f'l{i}_ln2_g'], f'l{i}_ln2', grads)

            # x_mid = x + o(attn(ln1(x)))
            d_att = self._linear_bwd(d_xmid, lc['att'], f'l{i}_o', grads)
            d_att = d_att.reshape(B, T, H, hd).transpose(0, 2, 1, 3)
            probs, q, k, v = lc['probs'], lc['q'], lc['k'], lc['v']

            d_v = probs.transpose(0, 1, 3, 2) @ d_att
            d_probs = d_att @ v.transpose(0, 1, 3, 2)
            d_scores = probs * (d_probs - (d_probs * probs).sum(axis=-1, keepdims=True))
            scale = 1.0 / np.sqrt(hd)
            d_q = (d_scores @ k) * scale
            d_k = (d_scores.transpose(0, 1, 3, 2) @ q) * scale

            def unshape(a):
                return a.transpose(0, 2, 1, 3).reshape(B, T, D)

            d_x1 = (self._linear_bwd(unshape(d_q), lc['x1'], f'l{i}_q', grads)
                    + self._linear_bwd(unshape(d_k), lc['x1'], f'l{i}_k', grads)
                    + self._linear_bwd(unshape(d_v), lc['x1'], f'l{i}_v', grads))
            dx = d_xmid + self._ln_bwd(d_x1, lc['ln1'], p[f'l{i}_ln1_g'], f'l{i}_ln1', grads)

        g_tok = np.zeros_like(p['tok'])
        np.add.at(g_tok, c['idx'], dx)
        grads['tok'] = g_tok
        g_pos = np.zeros_like(p['pos'])
        g_pos[:T] = dx.sum(axis=0)
        grads['pos'] = g_pos

        return loss, grads

    # ---------- optimizer ----------

    def step(self, grads, lr: float = 3e-3, clip: float = 1.0,
             beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8):
        """Adam с обрезкой глобальной нормы градиента."""
        if clip:
            norm = np.sqrt(sum(float((g ** 2).sum()) for g in grads.values()))
            if norm > clip:
                scale = clip / (norm + 1e-12)
                grads = {k: g * scale for k, g in grads.items()}

        self.t += 1
        for k, g in grads.items():
            self.m[k] = beta1 * self.m[k] + (1 - beta1) * g
            self.v[k] = beta2 * self.v[k] + (1 - beta2) * (g * g)
            mhat = self.m[k] / (1 - beta1 ** self.t)
            vhat = self.v[k] / (1 - beta2 ** self.t)
            self.model[k] -= lr * mhat / (np.sqrt(vhat) + eps)

    def train(self, data, steps: int = 1000, batch_size: int = 32, lr: float = 3e-3,
              verbose: int = 100, seed: int = 0, clip: float = 1.0,
              lr_min: float | None = None, warmup: int = 0):
        """Обучение на потоке токенов: предсказываем следующий байт по окну ctx_len.

        Если задан lr_min != lr, после warmup шагов lr плавно снижается по косинусу.
        """
        data = np.asarray(data, dtype=np.int64)
        T = self.ctx_len
        if len(data) <= T + 1:
            raise ValueError(f'Нужно хотя бы {T + 2} токенов, получено {len(data)}')
        if lr_min is None:
            lr_min = lr
        rng = np.random.default_rng(seed)
        losses = []

        for step_i in range(steps):
            if warmup and step_i < warmup:
                cur_lr = lr * (step_i + 1) / warmup
            elif steps > 1 and lr_min != lr:
                prog = (step_i - warmup) / max(1, steps - 1 - warmup)
                prog = min(1.0, max(0.0, prog))
                cur_lr = lr_min + 0.5 * (lr - lr_min) * (1 + math.cos(math.pi * prog))
            else:
                cur_lr = lr

            starts = rng.integers(0, len(data) - T - 1, size=batch_size)
            idx = np.stack([data[s:s + T] for s in starts])
            tgt = np.stack([data[s + 1:s + T + 1] for s in starts])
            loss, grads = self.backward(idx, tgt)
            self.step(grads, lr=cur_lr, clip=clip)
            losses.append(loss)

            if verbose and (step_i % verbose == 0 or step_i == steps - 1):
                print(f'Step {step_i}, Loss: {loss:.4f}, LR: {cur_lr:.2e}')

        return losses

    # ---------- generation ----------

    def generate(self, tokens, n_tokens: int = 200, temperature: float = 0.8,
                 seed: int | None = None):
        """Авторегрессивная генерация: tokens -> n_tokens новых токенов."""
        rng = np.random.default_rng(seed)
        ids = [int(t) for t in tokens]
        if not ids:
            ids = [0]
        for _ in range(n_tokens):
            window = np.array(ids[-self.ctx_len:], dtype=np.int64)[None, :]
            logits, _ = self.forward(window)
            last = logits[0, -1].astype(np.float64)
            if temperature <= 0:
                nxt = int(np.argmax(last))
            else:
                z = (last - last.max()) / temperature
                prob = np.exp(z)
                prob /= prob.sum()
                nxt = int(rng.choice(len(prob), p=prob))
            ids.append(nxt)
        return ids

    # ---------- save / load ----------

    def save(self, path):
        cfg = dict(vocab_size=self.vocab_size, ctx_len=self.ctx_len,
                   d_model=self.d_model, n_heads=self.n_heads,
                   n_layers=self.n_layers, d_ff=self.d_ff)
        np.savez(path, **cfg, **{f'p_{k}': v for k, v in self.model.items()})

    @classmethod
    def load(cls, path):
        z = np.load(path)
        m = cls(vocab_size=int(z['vocab_size']), ctx_len=int(z['ctx_len']),
                d_model=int(z['d_model']), n_heads=int(z['n_heads']),
                n_layers=int(z['n_layers']), d_ff=int(z['d_ff']))
        for k in m.model:
            m.model[k] = z[f'p_{k}']
        return m
