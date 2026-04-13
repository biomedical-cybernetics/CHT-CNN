from collections.abc import Iterable, Mapping

import torch
from torch.optim import SGD

from muon import SingleDeviceMuon


class NormSGD(SGD):
    """SGD variant with always-on second-moment velocity normalization."""

    def __init__(
        self,
        params,
        lr=1e-3,
        momentum=0,
        dampening=0,
        weight_decay=0,
        nesterov=False,
        *,
        maximize=False,
        beta2=0.99,
        eps=1e-8,
    ):
        super().__init__(
            params,
            lr=lr,
            momentum=momentum,
            dampening=dampening,
            weight_decay=weight_decay,
            nesterov=nesterov,
            maximize=maximize,
        )
        if not 0.0 <= beta2 < 1.0:
            raise ValueError(f'Invalid beta2 value: {beta2}')
        if eps <= 0.0:
            raise ValueError(f'Invalid eps value: {eps}')
        for group in self.param_groups:
            group['beta2'] = beta2
            group['eps'] = eps

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            weight_decay = group['weight_decay']
            momentum = group['momentum']
            dampening = group['dampening']
            nesterov = group['nesterov']
            lr = group['lr']
            maximize = group['maximize']
            beta2 = group['beta2']
            eps = group['eps']

            for p in group['params']:
                if p.grad is None:
                    continue

                grad = p.grad
                if maximize:
                    grad = -grad

                if weight_decay != 0:
                    grad = grad.add(p, alpha=weight_decay)

                state = self.state[p]
                if 'velocity' not in state:
                    state['velocity'] = torch.zeros_like(p, dtype=torch.float32)
                    state['velocity_step'] = 0

                g32 = grad.float()
                velocity = state['velocity']
                state['velocity_step'] += 1

                velocity.mul_(beta2).addcmul_(g32, g32, value=(1 - beta2))
                bc2 = 1 - beta2 ** state['velocity_step']
                v_hat = velocity / bc2
                grad_norm = g32 / (v_hat.sqrt() + eps)
                d_p = grad_norm.to(dtype=p.dtype)

                if momentum != 0:
                    buf = state.get('momentum_buffer')
                    if buf is None:
                        buf = torch.clone(d_p).detach()
                        state['momentum_buffer'] = buf
                    else:
                        buf.mul_(momentum).add_(d_p, alpha=(1 - dampening))

                    if nesterov:
                        d_p = d_p.add(buf, alpha=momentum)
                    else:
                        d_p = buf

                p.add_(d_p, alpha=-lr)

        return loss

def _iter_optimizer_params(optimizer):
    for group in optimizer.param_groups:
        for param in group['params']:
            yield param


def _iter_param_mask_pairs(param_masks):
    if isinstance(param_masks, Mapping):
        yield from param_masks.items()
        return

    if isinstance(param_masks, Iterable):
        for item in param_masks:
            if not isinstance(item, Iterable):
                raise TypeError('Each item in param_masks must be an iterable pair of (param, mask).')
            param, mask = item
            yield param, mask
        return

    raise TypeError('param_masks must be a mapping or iterable of (param, mask) pairs.')


def _mask_buffer_like_weight(buf, mask):
    """
    Match the `mask` usage in `cht_layer_ch.py::Conv2d_CHT.forward`.

    In `forward`, 2D masks shaped like (c_out, c_in) are reshaped to
    (c_out, c_in, 1, 1) so they broadcast across the kernel spatial dims.
    Optimizer momentum buffers should be masked the same way.
    """
    mask_on_buf = mask.to(device=buf.device)
    if mask_on_buf.dtype != buf.dtype:
        mask_on_buf = mask_on_buf.to(dtype=buf.dtype)

    if mask_on_buf.shape == buf.shape:
        return mask_on_buf

    # Conv2d_CHT case: weight/buf is (c_out, c_in, kH, kW),
    # mask is (c_out, c_in).
    if mask_on_buf.ndim == 2 and buf.ndim == 4:
        if (
            mask_on_buf.shape[0] == buf.shape[0]
            and mask_on_buf.shape[1] == buf.shape[1]
        ):
            return mask_on_buf.view(buf.shape[0], buf.shape[1], 1, 1)

    return mask_on_buf


@torch.no_grad()
def reset_momentum(optimizer, params=None):
    if isinstance(optimizer, torch.optim.SGD) or isinstance(optimizer, SingleDeviceMuon):
        target_params = params if params is not None else _iter_optimizer_params(optimizer)
        for param in target_params:
            state = optimizer.state.get(param)
            if not state:
                continue
            state.pop('momentum_buffer', None)
    elif isinstance(optimizer, torch.optim.AdamW):
        target_params = params if params is not None else _iter_optimizer_params(optimizer)
        for param in target_params:
            state = optimizer.state.get(param)
            if not state:
                continue
            # For AdamW, keeping partial state (e.g. only `step`) breaks lazy init
            # in `optimizer.step()` and may raise KeyError for missing moments.
            # Clear full per-parameter state so AdamW can reinitialize safely.
            state.clear()
    else:
        raise NotImplementedError(
            f'Optimizer type {type(optimizer).__name__} is not supported yet in reset_momentum.'
        )


@torch.no_grad()
def mask_momentum(optimizer, param_masks):
    if isinstance(optimizer, torch.optim.SGD) or isinstance(optimizer, SingleDeviceMuon):
        for param, mask in _iter_param_mask_pairs(param_masks):
            state = optimizer.state.get(param)
            if not state or 'momentum_buffer' not in state:
                print(f'[DEBUG] No momentum buffer found for param.')
                continue

            buf = state['momentum_buffer']
            mask_on_buf = _mask_buffer_like_weight(buf, mask)
            buf.mul_(mask_on_buf)
    elif isinstance(optimizer, torch.optim.AdamW):
        for param, mask in _iter_param_mask_pairs(param_masks):
            state = optimizer.state.get(param)
            if not state:
                continue

            mask_on_state = mask

            # First moment
            if 'exp_avg' in state and state['exp_avg'] is not None:
                buf = state['exp_avg']
                mask_on_buf = _mask_buffer_like_weight(buf, mask_on_state)
                buf.mul_(mask_on_buf)

            # Second moment
            if 'exp_avg_sq' in state and state['exp_avg_sq'] is not None:
                buf = state['exp_avg_sq']
                mask_on_buf = _mask_buffer_like_weight(buf, mask_on_state)
                buf.mul_(mask_on_buf)

            # Present only when amsgrad=True
            if 'max_exp_avg_sq' in state and state['max_exp_avg_sq'] is not None:
                buf = state['max_exp_avg_sq']
                mask_on_buf = _mask_buffer_like_weight(buf, mask_on_state)
                buf.mul_(mask_on_buf)
    else:
        raise NotImplementedError(
            f'Optimizer type {type(optimizer).__name__} is not supported yet in mask_momentum.'
        )
