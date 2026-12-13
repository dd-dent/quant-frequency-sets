"""train.py plus the matched-noise formats of noise.py (noise_int8, noise_trit), read on clean weights.
python train_a3.py SEED SPLIT FMT [STEPS]; SEED picks the init, SPLIT the data split (the re-init control uses SEED != SPLIT).
Writes cells/<fmt>_s<seed>_sp<split>/{final.pt, log.json}, checkpoints every 1000 steps."""
import os, sys, json, time, torch, torch.nn.functional as F
from common import *
import noise   # A3: noise_int8 / noise_trit formats

seed, split, fmt = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
STEPS = int(sys.argv[4]) if len(sys.argv) > 4 else 12000
torch.set_num_threads(1)
torch.manual_seed(seed)
out = f"cells/{fmt}_s{seed}_sp{split}"; os.makedirs(out, exist_ok=True)
x, y, tr, te = data(split)
net = Net()
if os.environ.get("RO_INIT"): net.load_state_dict(torch.load(f"inits/init_s{seed}.pt"))   # ship the init to foreign boxes (randn differs by ISA)
opt = torch.optim.AdamW(net.parameters(), lr=LR, weight_decay=WD, betas=(0.9, 0.98))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(s / 10, 1))


def fq(params):
    if fmt == "fp32": return params
    o = {}
    for n, w in params.items():
        if n in PERM:
            blk, vs = to_blocks(n, w)
            q = QF[fmt](blk.detach())
            o[n] = from_blocks(n, blk + (q - blk).detach(), vs)   # STE
        else:
            o[n] = w
    return o


log = []; t0 = time.time()
for step in range(STEPS + 1):
    if step % 500 == 0:
        with torch.no_grad():
            p0 = dict(net.named_parameters())
            lo = net(x, p0 if fmt.startswith("noise") else fq(p0))   # noise arms are read on clean weights
            tea = (lo[te].argmax(-1) == y[te]).float().mean().item()
            tra = (lo[tr].argmax(-1) == y[tr]).float().mean().item()
            cv = carve(lo.double().numpy())
        log.append(dict(step=step, train_acc=tra, test_acc=tea, keys=cv["keys"], allpairs=cv["acc"]))
        if step % 1000 == 0:
            torch.save({k: v.detach().clone() for k, v in net.state_dict().items()}, f"{out}/f{step:06d}.pt")
            print(f"{out} {step} tr {tra:.3f} te {tea:.3f} keys {cv['keys']} {time.time()-t0:.0f}s", flush=True)
    loss = F.cross_entropy(net(x[tr], fq(dict(net.named_parameters()))), y[tr])
    opt.zero_grad(); loss.backward(); opt.step(); sched.step()
torch.save({k: v.detach().clone() for k, v in net.state_dict().items()}, f"{out}/final.pt")
json.dump(log, open(f"{out}/log.json", "w"))
