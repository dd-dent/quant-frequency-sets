"""Established progress and mechanism measures on every saved checkpoint of the main run.
Nanda et al. 2023 (2301.05217): restricted loss (test), excluded loss (train), Gini of W_E Fourier norms,
  embedding-key ranking vs carved set.
python established_measures.py SHARD NSHARDS OUTDIR; checkpoints f0*.pt every 1000 steps."""
import sys, os, glob, json, re
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))   # common.py
import numpy as np, torch, torch.nn.functional as F
from common import *
torch.set_num_threads(1)

ROOT = sys.argv[3] if len(sys.argv) > 3 else 'out'   # the run's output dir: one subdir per machine, each holding cells/
ARANGE = np.arange(P)
COS = np.cos(2*np.pi*np.outer(FREQS, ARANGE)/P); SIN = np.sin(2*np.pi*np.outer(FREQS, ARANGE)/P)


def fq(fmt, p):
    if fmt == 'fp32': return p
    o = {}
    for n, w in p.items():
        if n in PERM:
            blk, vs = to_blocks(n, w); o[n] = from_blocks(n, QF[fmt](blk), vs)
        else: o[n] = w
    return o


def fwd_emb(p, e):   # e: (B,3,D) residual inputs (embedding + pos), returns logits
    r = e
    q = torch.einsum("bd,hde->bhe", r[:, -1], p["W_Q"]); k = torch.einsum("bsd,hde->bhse", r, p["W_K"])
    v = torch.einsum("bsd,hde->bhse", r, p["W_V"])
    a = (torch.einsum("bhe,bhse->bhs", q, k) / (D // H) ** 0.5).softmax(-1)
    z = torch.einsum("bhs,bhse->bhe", a, v)
    mid = r[:, -1] + torch.einsum("bhe,hed->bd", z, p["W_O"])
    out = mid + F.relu(mid @ p["W_in"] + p["b_in"]) @ p["W_out"] + p["b_out"]
    return out @ p["W_U"]


def gini(x):
    x = np.sort(np.abs(x)); n = len(x)
    return float((2*np.arange(1, n+1) - n - 1).dot(x) / (n * x.sum()))




def measure(fmt, split, sd):
    p = fq(fmt, {k: v.double() for k, v in sd.items()})
    x, y, tr, te = data(split)
    with torch.no_grad(): lo = fwd_emb(p, p["W_E"][x] + p["W_pos"]).numpy()
    cv = carve(lo); keys = cv['keys']
    L = lo - lo.mean(1, keepdims=True)
    yy = y.numpy()
    def ce(Z, idx):
        Z = torch.tensor(Z[idx]); return float(F.cross_entropy(Z, torch.tensor(yy[idx])))
    # restricted: logits = sum over key k of alpha_k cos(w_k d + phi_k), d = a+b-c
    def rule(ks):
        R = np.zeros_like(L)
        for kk in ks:
            R += cv['alpha'][kk-1] * np.cos(2*np.pi*kk*D_RES/P + cv['phi'][kk-1])
        return R
    R = rule(keys)
    full_te, full_tr = ce(lo, te.numpy()), ce(lo, tr.numpy())
    restr_te = ce(R, te.numpy()); excl_tr = ce(L - R, tr.numpy())
    restr_acc = float((R.argmax(1) == yy).mean())
    agree = float((R.argmax(1) == lo.argmax(1)).mean())          # carved-rule decision agreement
    # Nanda embedding keys: Fourier norms of W_E over tokens
    E = p["W_E"][:P].numpy()
    en = np.sqrt(((COS @ E)**2).sum(1) + ((SIN @ E)**2).sum(1))
    g = gini(en)
    ek = sorted((np.argsort(-en)[:max(len(keys), 1)] + 1).tolist())
    return dict(keys=keys, emb_keys=ek, acc=cv['acc'], frac_d=cv['frac_d'], full_te=full_te, full_tr=full_tr,
                restr_te=restr_te, excl_tr=excl_tr, restr_acc=restr_acc, agree=agree, gini=g)


rows = []
cells = sorted(glob.glob(f'{ROOT}/*/cells/*'))
SH, NS = int(sys.argv[1]), int(sys.argv[2]); cells = cells[SH::NS]
for c in cells:
    box = c.split('/')[-3]; m = re.match(r'(.+)_s(\d+)_sp(\d+)', os.path.basename(c))
    fmt, seed, split = m.group(1), int(m.group(2)), int(m.group(3))
    cks = sorted(glob.glob(f'{c}/f0*.pt'))
    for ck in cks:
        step = int(os.path.basename(ck)[1:7])
        r = measure(fmt, split, torch.load(ck))
        r.update(box=box, fmt=fmt, seed=seed, step=step); rows.append(r)
    print(box, fmt, seed, len(cks), rows[-1]['agree'], flush=True)
json.dump(rows, open(f'established_measures_{SH}.json', 'w'))
