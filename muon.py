"""Muon optimizer (single-device version).

A minimal, self-contained implementation of the Muon optimizer
(Keller Jordan et al., https://github.com/KellerJordan/Muon).

Muon uses Newton-Schulz orthogonalization on the momentum of 2D+ parameter
matrices (here, 4D conv weights are reshaped to 2D) and a standard SGD update
for the remaining parameters. This single-device implementation is sufficient
for non-distributed single-GPU training.
"""

import torch
from torch.optim.optimizer import Optimizer


def zeropower_via_newtonschulz5(G, steps=5, eps=1e-7):
    """Newton-Schulz iteration to compute (G G^T)^{-1/2} G.

    Orthogonalizes the matrix G in place-ish (returns a new tensor).
    """
    assert G.ndim >= 2, f"zeropower_via_newtonschulz5: G must be at least 2D, got {G.ndim}D"
    X = G.bfloat16() if G.dtype != torch.float32 else G.clone()
    if G.dtype != torch.float32:
        X = G.to(torch.float32)
    else:
        X = G.clone()
    X = X / (X.norm() + eps)
    a, b, c = (3.4445, -4.7750, 2.0315)
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    return X.to(G.dtype)


class SingleDeviceMuon(Optimizer):
    """Muon optimizer for a single device.

    Args:
        params: iterable of parameters to optimize (typically 4D conv weights).
        lr: learning rate.
        momentum: momentum factor for the buffered update.
        weight_decay: weight decay applied to the parameters.
    """

    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0):
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            momentum = group['momentum']
            weight_decay = group['weight_decay']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad

                # Apply weight decay to the gradient (decoupled style).
                if weight_decay != 0.0:
                    grad = grad.add(p, alpha=weight_decay)

                state = self.state[p]
                if 'momentum_buffer' not in state:
                    state['momentum_buffer'] = torch.zeros_like(grad)

                buf = state['momentum_buffer']
                buf.mul_(momentum).add_(grad, alpha=1.0 - momentum)

                # Orthogonalize the momentum buffer via Newton-Schulz.
                if buf.ndim >= 2:
                    shape = buf.shape
                    if buf.ndim > 2:
                        buf_2d = buf.reshape(shape[0], -1)
                    else:
                        buf_2d = buf
                    update = zeropower_via_newtonschulz5(buf_2d)
                    if buf.ndim > 2:
                        update = update.reshape(shape)
                else:
                    update = buf

                p.add_(update, alpha=-lr)

        return loss
