class TopoAdaMuon24v2(Optimizer):
    """TopoAdaMuon v2: sparse-aware Adam with full-gradient tracking and
    mask-transition momentum reset.

    Key differences from v1:
    1. v-buffer tracks ALL gradient positions (not just masked) — warm v for
       regrown weights at mask transitions
    2. Momentum reset for newly grown positions (m[grown] = 0 at mask refresh)
    3. No Newton-Schulz correction (dropped: saves 5 matmuls/step, only +0.017)
    4. No fan-ratio LR scaling (dropped: Adam's v handles per-element scaling)

    Result: near-zero overhead vs AdamW, but with topology-aware state management.

    Only used for sparse MLP params (optimizer_scope='sparse_mlp_only').
    Attention/embeddings/1D params use a separate AdamW instance.

    Args:
        params: 2D sparse MLP parameter tensors
        lr: learning rate (default: 0.02, scaled by cosine schedule in train.py)
        beta1: momentum decay (default: 0.95)
        beta2: second moment decay (default: 0.99)
        weight_decay: decoupled weight decay (default: 0.1)
        adamw_lr_ref: reference AdamW LR for weight-decay matching
        match_adamw_decay: if True, scale wd so per-step shrink matches AdamW
        eps: numerical stability (default: 1e-8)
    """

    def __init__(self, params, lr=0.02, beta1=0.95, beta2=0.99,
                 weight_decay=0.1, adamw_lr_ref=1.5e-4,
                 match_adamw_decay=True, eps=1e-8):
        defaults = dict(
            lr=lr, beta1=beta1, beta2=beta2,
            weight_decay=weight_decay,
            adamw_lr_ref=adamw_lr_ref, match_adamw_decay=match_adamw_decay,
            eps=eps,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = group['lr']
            beta1 = group['beta1']
            beta2 = group['beta2']
            weight_decay = group['weight_decay']
            adamw_lr_ref = group['adamw_lr_ref']
            match_adamw_decay = group['match_adamw_decay']
            eps = group['eps']

            for p in group['params']:
                if p.grad is None:
                    continue
                grad = p.grad
                if not torch.isfinite(grad).all():
                    continue

                # ---- Sparse detection ----
                mask = getattr(p, 'mask', None)
                is_sparse = (mask is not None
                             and getattr(p, 'mode', 'dense') == 'sparse')

                # ---- State initialization ----
                state = self.state[p]
                if 'm' not in state:
                    state['m'] = torch.zeros_like(p, dtype=torch.float32)
                    state['v'] = torch.zeros_like(p, dtype=torch.float32)
                    state['refresh_id'] = -1
                    state['step'] = 0

                state['step'] += 1

                # ---- Mask-transition momentum reset ----
                rid = getattr(p, 'refresh_id', 0)
                if rid != state['refresh_id']:
                    prev_mask = getattr(p, 'prev_mask', None)
                    if prev_mask is not None and is_sparse:
                        grown = mask & ~prev_mask       # newly activated
                        state['m'][grown] = 0           # fresh momentum
                        # v[grown] stays warm from full-gradient tracking
                    state['refresh_id'] = rid

                # ---- Full-gradient Adam with bias correction ----
                g32 = grad.float()
                m = state['m']
                v = state['v']
                t = state['step']

                # v tracks full gradient — NOT masked
                v.mul_(beta2).addcmul_(g32, g32, value=(1 - beta2))

                # Bias correction (critical for stability at longer training)
                bc2 = 1 - beta2 ** t
                v_hat = v / bc2

                ghat = g32 / (v_hat.sqrt() + eps)

                m.mul_(beta1).add_(ghat, alpha=(1 - beta1))

                # Nesterov-style work with bias-corrected momentum
                bc1 = 1 - beta1 ** t
                work = ghat.mul(1 - beta1).add(m, alpha=beta1 / bc1)

                # ---- Masked update (only active positions) ----
                if is_sparse:
                    u = work * mask.to(work.dtype)
                else:
                    u = work

                # ---- Weight decay ----
                if weight_decay != 0:
                    if match_adamw_decay and lr > 0:
                        wd_eff = weight_decay * (adamw_lr_ref / lr)
                    else:
                        wd_eff = weight_decay
                    p.mul_(1 - lr * wd_eff)

                # ---- Apply update (no fan-ratio scaling) ----
                p.add_(u.to(p.dtype), alpha=-lr)

        return loss