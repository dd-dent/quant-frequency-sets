"""Rule oracles (toy half): twin modadd net, carve, block quantizers, rule-Fisher footprints.
Twin net = expert-system/code/train.py (1 layer, 4 heads, d128, MLP512, no LN), parameterised by seed/split."""
import math, torch, torch.nn as nn, torch.nn.functional as F, numpy as np

P = 97
D, H, DM = 128, 4, 512
FRAC, LR, WD = 0.3, 1e-3, 1.0
BLOCK = 32
FREQS = np.arange(1, P // 2 + 1)


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_E = nn.Parameter(torch.randn(P + 1, D) / D**0.5)
        self.W_pos = nn.Parameter(torch.randn(3, D) / D**0.5)
        self.W_Q = nn.Parameter(torch.randn(H, D, D // H) / D**0.5)
        self.W_K = nn.Parameter(torch.randn(H, D, D // H) / D**0.5)
        self.W_V = nn.Parameter(torch.randn(H, D, D // H) / D**0.5)
        self.W_O = nn.Parameter(torch.randn(H, D // H, D) / D**0.5)
        self.W_in = nn.Parameter(torch.randn(D, DM) / D**0.5)
        self.b_in = nn.Parameter(torch.zeros(DM))
        self.W_out = nn.Parameter(torch.randn(DM, D) / DM**0.5)
        self.b_out = nn.Parameter(torch.zeros(D))
        self.W_U = nn.Parameter(torch.randn(D, P) / D**0.5)

    def forward(self, x, p=None, cache=None):
        p = p if p is not None else dict(self.named_parameters())
        r = p["W_E"][x] + p["W_pos"]
        q = torch.einsum("bd,hde->bhe", r[:, -1], p["W_Q"])
        k = torch.einsum("bsd,hde->bhse", r, p["W_K"])
        v = torch.einsum("bsd,hde->bhse", r, p["W_V"])
        a = (torch.einsum("bhe,bhse->bhs", q, k) / (D // H) ** 0.5).softmax(-1)
        z = torch.einsum("bhs,bhse->bhe", a, v)
        mid = r[:, -1] + torch.einsum("bhe,hed->bd", z, p["W_O"])
        pre = mid @ p["W_in"] + p["b_in"]
        h = F.relu(pre)
        out = mid + h @ p["W_out"] + p["b_out"]
        if cache is not None:
            cache.update(pre=pre, h=h)
        return out @ p["W_U"]


def data(split):
    a, b = torch.meshgrid(torch.arange(P), torch.arange(P), indexing="ij")
    x = torch.stack([a.flatten(), b.flatten(), torch.full((P * P,), P)], 1)
    y = (x[:, 0] + x[:, 1]) % P
    g = torch.Generator().manual_seed(split)
    perm = torch.randperm(P * P, generator=g)
    n = int(FRAC * P * P)
    return x, y, perm[:n], perm[n:]


X_ALL = data(0)[0]
A_ = X_ALL[:, 0].numpy(); B_ = X_ALL[:, 1].numpy(); S_ = (A_ + B_) % P
D_RES = (S_[:, None] - np.arange(P)[None, :]) % P       # residue a+b-c


# ---------------- carve (same recipe as flight-cook cell.py / expert-system extract.py)
def carve(lo, rel=0.05):
    lo = np.asarray(lo, np.float64)
    L = lo - lo.mean(1, keepdims=True)
    d = D_RES
    g = np.bincount(d.ravel(), weights=L.ravel(), minlength=P) / np.bincount(d.ravel(), minlength=P)
    frac_d = float(np.sum(g[d] ** 2) / np.sum(L ** 2))
    G = np.fft.rfft(g)
    al = 2 * np.abs(G[1:P // 2 + 1]) / P
    ph = np.angle(G[1:P // 2 + 1])
    top = float(al.max())
    keys = [int(k) for k, a in zip(FREQS, al) if a >= rel * top]
    return dict(keys=keys, alpha=al, phi=ph, frac_d=frac_d,
                acc=float((lo.argmax(1) == S_).mean()))


def logits(net, p=None):
    with torch.no_grad():
        return net(X_ALL, p).double().numpy()


# ---------------- block quantizers.  Each param is viewed with its reduction dim last, chunked into 32s.
PERM = {"W_E": None, "W_pos": None, "W_Q": (0, 2, 1), "W_K": (0, 2, 1), "W_V": (0, 2, 1),
        "W_O": (0, 2, 1), "W_in": (1, 0), "W_out": (1, 0), "W_U": (1, 0)}
QUANT = list(PERM)          # biases stay fp32


def to_blocks(name, w):
    pm = PERM[name]
    v = w.permute(*pm) if pm else w
    return v.contiguous().reshape(-1, BLOCK), v.shape


def from_blocks(name, blk, vshape):
    pm = PERM[name]
    v = blk.reshape(vshape)
    if pm:
        inv = [0] * len(pm)
        for i, j in enumerate(pm): inv[j] = i
        v = v.permute(*inv)
    return v.contiguous()


E2M1 = torch.tensor([0., 0.5, 1., 1.5, 2., 3., 4., 6.])


def q_int(b, bits):
    qm = 2 ** (bits - 1) - 1
    s = b.abs().amax(1, keepdim=True).clamp_min(1e-12) / qm
    return (b / s).round().clamp(-qm, qm) * s


def q_mxfp4(b):
    amax = b.abs().amax(1, keepdim=True).clamp_min(1e-30)
    X = torch.exp2(torch.floor(torch.log2(amax)) - 2)      # OCP MX: shared E8M0 scale, emax(E2M1)=2
    t = (b / X).clamp(-6, 6)
    idx = (t.abs().unsqueeze(-1) - E2M1).abs().argmin(-1)   # round to nearest representable
    return torch.sign(t) * E2M1[idx] * X


def q_trit(b):
    s = b.abs().mean(1, keepdim=True).clamp_min(1e-12)      # BitNet b1.58 absmean
    return (b / s).round().clamp(-1, 1) * s


QF = {"int8": lambda b: q_int(b, 8), "int4": lambda b: q_int(b, 4), "mxfp4": q_mxfp4, "trit": q_trit,
      "fp32": lambda b: b}
BITS = {"fp32": 32, "int8": 8.5, "int4": 4.5, "mxfp4": 4.25, "trit": 2.08}   # incl. scale overhead per 32


def quantize(params, fmt_of_block):
    """fmt_of_block: str (uniform) or dict name -> list[str] per block. Returns new param dict + zero masks."""
    out, zeroed = {}, {}
    for n, w in params.items():
        if n not in PERM:
            out[n] = w; continue
        blk, vs = to_blocks(n, w.detach())
        if isinstance(fmt_of_block, str):
            qb = QF[fmt_of_block](blk)
        else:
            fm = fmt_of_block[n]; qb = blk.clone()
            for f in set(fm):
                m = torch.tensor([x == f for x in fm])
                qb[m] = QF[f](blk[m])
        zeroed[n] = ((qb == 0) & (blk != 0))
        out[n] = from_blocks(n, qb, vs)
    return out, zeroed


# ---------------- footprints: per-weight sensitivities, all returned in block layout (name -> (nblk, 32))
def rule_scores_fn(net, keys, phis):
    """s_k(x) = projection of centered logits on cos(w_k(a+b-c)+phi_k): the rule's amplitude at input x."""
    c = torch.arange(P, dtype=torch.float64)
    bases = []
    for k, ph in zip(keys, phis):
        bases.append(torch.cos(2 * math.pi * k * (torch.tensor(S_[:, None], dtype=torch.float64) - c) / P + ph) * 2 / P)
    return torch.stack(bases, 0).float()          # (K, N, P)


def footprints(net, keys, phis, n_in=2048, seed=0):
    from torch.func import functional_call, vmap, grad
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(P * P, generator=g)[:n_in]
    base = rule_scores_fn(net, keys, phis)[:, idx]          # (K, n, P)
    params = {k: v.detach() for k, v in net.named_parameters()}

    def s_k(p, x, bk):
        lo = net(x[None], p)[0]
        lo = lo - lo.mean()
        return (lo * bk).sum()

    def outfish(p, x, c):
        lo = net(x[None], p)[0]
        return (F.log_softmax(lo, -1) * c).sum()

    K = len(keys)
    acc = {k: [torch.zeros_like(v) for _ in range(K)] for k, v in params.items()}
    accF = {k: torch.zeros_like(v) for k, v in params.items()}
    xs = X_ALL[idx]
    with torch.no_grad():
        probs = net(xs).softmax(-1)
    cs = F.one_hot(torch.multinomial(probs, 1, generator=g)[:, 0], P).float()
    for i in range(0, n_in, 256):
        xb = xs[i:i + 256]
        for r in range(K):
            gr = vmap(grad(s_k), in_dims=(None, 0, 0))(params, xb, base[r, i:i + 256])
            for n in params: acc[n][r] += (gr[n] ** 2).sum(0)
        gf = vmap(grad(outfish), in_dims=(None, 0, 0))(params, xb, cs[i:i + 256])
        for n in params: accF[n] += (gf[n] ** 2).sum(0)
    rule = {n: torch.stack([to_blocks(n, acc[n][r] / n_in)[0] for r in range(K)], 0) for n in QUANT}   # (K, nblk, 32)
    fish = {n: to_blocks(n, accF[n] / n_in)[0] for n in QUANT}
    return rule, fish


# ---------------- phase 7 (axis test: level count vs clipping vs scale rule). Appended 2026-12-09, after phases 1-6 code was frozen.
def q_int8_mean(b):          # 255 levels, but clipped at the block's mean |w| (the clip point of q_trit's top level)
    s = b.abs().mean(1, keepdim=True).clamp_min(1e-12) / 127
    return (b / s).round().clamp(-127, 127) * s


def q_trit_amax(b):          # 3 levels, scale = block absmax: nothing clips, small weights round to 0
    s = b.abs().amax(1, keepdim=True).clamp_min(1e-12)
    return (b / s).round().clamp(-1, 1) * s


def q_bin(b):                # 1 bit: sign * block mean |w| (BitNet b1)
    return torch.where(b >= 0, 1.0, -1.0) * b.abs().mean(1, keepdim=True)


QF.update({"int8_mean": q_int8_mean, "trit_amax": q_trit_amax, "bin": q_bin})
