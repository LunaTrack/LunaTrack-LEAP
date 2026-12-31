"""Where training runs: the CPU by default, else on request
- CUDA: an NVIDIA card, with a CUDA build of PyTorch;
- DirectML: AMD/Intel GPUs on Windows (torch-directml pins an older torch), but see below.

Don't train on DirectML: with torch-directml 0.2.5.dev240914 the forward pass matches the CPU but the backward pass doesn't once a tensor
passes about 2-3 M elements (the h-swish blocks: 5% wrong at 128x28x28x32, 12% at x64;
the whole model's gradients 23% off at batch 64). A run trained that way broke. Kept
under 8 frames per pass it matches, but then it is only ~1.5x faster than the CPU.

AdamW here is written with plain tensor ops: torch's AdamW uses lerp, which DirectML
doesn't have, and falls back to the CPU on every step.
"""

import math

import torch


def dml():
    """The DirectML device: adapter DML_INDEX if set, else the first that is not an NVIDIA
    card (that one trains through CUDA, and DirectML lists it too)."""
    import os

    import torch_directml

    if "DML_INDEX" in os.environ:
        return torch_directml.device(int(os.environ["DML_INDEX"]))
    names = [torch_directml.device_name(i) for i in range(torch_directml.device_count())]
    return torch_directml.device(next((i for i, n in enumerate(names) if "NVIDIA" not in n), 0))


def pick(name="cpu"):
    if name in ("auto", "cuda") and torch.cuda.is_available():
        return torch.device("cuda")
    if name == "cuda":
        raise RuntimeError("no CUDA device (it needs a CUDA build of PyTorch)")
    if name in ("auto", "dml"):
        try:
            return dml()
        except ImportError:
            if name == "dml":
                raise
    return torch.device("cpu")


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-2):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            b1, b2 = group["betas"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if not state:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m, v, g = state["m"], state["v"], p.grad
                p.mul_(1 - group["lr"] * group["weight_decay"])
                m.mul_(b1).add_(g, alpha=1 - b1)
                v.mul_(b2).addcmul_(g, g, value=1 - b2)
                size = group["lr"] * math.sqrt(1 - b2**t) / (1 - b1**t)
                p.addcdiv_(m, v.sqrt().add_(group["eps"]), value=-size)
