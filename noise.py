"""Addendum A3 control: float32 training with Gaussian weight noise matched, per block of 32 and per step,
to the RMS rounding error a format would apply to that block.  Registers QF['noise_int8'] and QF['noise_trit']."""
import torch
from common import QF, q_int, q_trit


def matched(qfn):
    def f(b):
        sigma = (qfn(b) - b).pow(2).mean(1, keepdim=True).sqrt()
        return b + torch.randn_like(b) * sigma
    return f


QF.update({"noise_int8": matched(lambda b: q_int(b, 8)), "noise_trit": matched(q_trit)})
