"""Regenerate inits/init_s{0..15}.pt and check them against the hashes below.  python make_inits.py

Each init is torch.manual_seed(seed); Net(), drawn on CPU with one thread. The shipped files were drawn on an Intel Xeon
(x86-64) with torch 2.15.0. torch's CPU random-number code can take a different path on other processors, so on some machines
the draw differs. This script then says so, and leaves those files out of inits/. Get them from the repository instead.
A hash covers the tensors (names and float32 bytes in sorted order), not the file, so it doesn't depend on how torch pickles."""
import hashlib, os, sys
for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[v] = "1"
import torch
from common import Net

INIT_SHA256 = {
    0: "361d7fb30c80b4fb50e691715e6bddfe6c324fcc250ee627a8577004af212ee3",
    1: "7b1d0f66a310d79ae52c924750b956992ff0181fb712fa7afe36e58da0953676",
    2: "d8cfe7d661bce2b999e831d093e2e4abcd8601c11e0d662707fac1d3d12dbd84",
    3: "b14d8188af26cdae12bcca07b37e45640e5115d39025ff6f3cd929b76d8133f4",
    4: "98947e176da24832ec9fa1a2cb57184e941c578127f2a33ca3ba374f3f895a13",
    5: "3298f1b966373614cd57ecbdc91bd4c4368f4ac51b663550ebb0478cd04613fe",
    6: "45d15173efd07929b43d968106ab829a130f54f334f6733327b8078d81b47abc",
    7: "6483ae35f4fd0968bc70e75ec205ca1b1dd0e14193b8f7ac8b1ea96b1c169ce3",
    8: "08a80a7aed0c1acdb0258887a569221e3f0e25418cbcdba5189dcd2e561b4add",
    9: "f0619c5edace29836e2aab189c5f98b72b89ac13ea0a341eab8e02a645e65dd9",
    10: "294ecb1806e38735da238cfc660ffd3d57638f2dba4d1ea9c5fc30e5b4adb238",
    11: "3c9e3c3b99c8ec69ffa9d0c5c24777e783891d75eb77519517b0b2055917125b",
    12: "98ebbc51217a8f88afb3d2d2f284b28a2ba51f108e777c5fa5469fe4163028d2",
    13: "6743971a6c9200e828b672e78b79702d8d54806154d90b292fde7cb15542fa7a",
    14: "e104abb23c9e20a65867f717239a2c2a522d50c76e96696d9f48f44315442914",
    15: "79189c6317729cb9ce5ed25dbe359a73f8c2491c6baafba3c2a44e64c23f8ccf",
}


def tensor_sha256(sd):
    h = hashlib.sha256()
    for k in sorted(sd):
        h.update(k.encode()); h.update(sd[k].detach().contiguous().numpy().tobytes())
    return h.hexdigest()


if __name__ == "__main__":
    torch.set_num_threads(1)
    os.makedirs("inits", exist_ok=True)
    bad = []
    for s, want in INIT_SHA256.items():
        path = f"inits/init_s{s}.pt"
        if os.path.exists(path):
            ok = tensor_sha256(torch.load(path)) == want
            print(f"seed {s:2}: {path} already present, {'matches' if ok else 'DOES NOT MATCH'}")
            if not ok: bad.append(s)
            continue
        torch.manual_seed(s); sd = {k: v.detach().clone() for k, v in Net().state_dict().items()}
        if tensor_sha256(sd) == want:
            torch.save(sd, path); print(f"seed {s:2}: regenerated, matches")
        else:
            bad.append(s); print(f"seed {s:2}: this processor draws a different init; not written")
    if bad:
        sys.exit(f"{len(bad)} of 16 inits missing or different (seeds {bad}): copy inits/ from the repository.")
    print("all 16 inits present and matching")
