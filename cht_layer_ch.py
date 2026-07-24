import torch
import torch.nn as nn
import torch.nn.functional as F
from dataclasses import dataclass
import math
import re
# from argparse import Namespace
from types import SimpleNamespace

from sparse_topology_initialization import create_dendritic_sparse_scheduler_wrap


@dataclass
class CHTConfig:
    sparsity: float
    link_update_ratio: float

    remove_method: str
    regrow_method: str
    ch_method: str
    
    soft: bool
    delta: float
    delta_max: float
    delta_d: float
    delta_remove: float
    
    use_ss: bool
    ss_sparsity_initial: float
    ss_k: int
    ss_duration: int

    init_method: str
    dnm_param: str

    percolation: bool
    
    # Haven't included in readme
    use_glia: bool
    glia_hiddensize: int
    glia_nonlinear: str
    glia_pooling_type: str

    use_lora: bool
    lora_hiddensize: int
    lora_loss_alignment: bool
    lora_activation: str

    # implemented later
    mlp_sparsity: float
    mwm_option: str
    mwm_duration: int
    regrow_zero: bool

    ds_option: str

    # Standard Squeeze-and-Excitation (input-oriented contextual modulation).
    # Baseline requested by reviewer: SE recalibrates the conv *input* (c_in),
    # in contrast to glia (transponder) which modulates the conv *output* (c_out).
    # se_hiddensize > 0 fixes the bottleneck width directly (for iso-hidden
    # comparison with glia); otherwise hidden = c_in // se_reduction.
    use_se: bool = False
    se_reduction: int = 16
    se_hiddensize: int = 0


class LearnableSigmoid(nn.Module):
    def __init__(self, init_alpha=1.0):
        super().__init__()
        # alpha 是可学习参数
        self.alpha = nn.Parameter(torch.tensor(init_alpha))

    def forward(self, x):
        alpha = torch.clamp(self.alpha, min=0.01, max=10.0)
        return torch.sigmoid(alpha * x)


class SEBlock(nn.Module):
    """Standard Squeeze-and-Excitation block (Hu et al., CVPR 2018).

    Input-oriented channel modulation: squeezes the *input* feature map with
    global average pooling, learns per-channel gates through a bottleneck MLP
    (channels -> channels//reduction -> channels), and recalibrates the same
    feature map. This is the input-oriented counterpart to glia's
    output-oriented (transponder) modulation.
    """

    def __init__(self, channels: int, reduction: int = 16, hidden: int | None = None):
        super().__init__()
        if hidden is None or hidden <= 0:
            hidden = max(1, channels // reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, hidden),
            nn.ReLU(inplace=True),
            nn.Linear(hidden, channels),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _, _ = x.size()
        z = self.pool(x).view(b, c)          # squeeze: (B, C)
        s = self.fc(z).view(b, c, 1, 1)      # excite:  (B, C, 1, 1) in (0, 1)
        return x * s                          # scale (input recalibration)


class Conv2d_CHT(nn.Module):

    @staticmethod
    def _parse_dnm_param(dnm_param: str) -> dict:
        if dnm_param is None:
            return {}
        text = str(dnm_param).strip()
        if not text:
            return {}

        chunks = []
        for segment in re.split(r'[;,]', text):
            segment = segment.strip()
            if not segment:
                continue
            if '=' in segment:
                chunks.append(segment)
                continue
            # support whitespace-separated key=value tokens
            for token in segment.split():
                token = token.strip()
                if token:
                    chunks.append(token)

        parsed = {}
        for token in chunks:
            if '=' not in token:
                continue
            key, value = token.split('=', 1)
            key = key.strip()
            value = value.strip()
            if key and value:
                parsed[key] = value
        return parsed

    def __init__(
        self, c_in, c_out, kernel_sz,
        cht_config: CHTConfig,
        *, padding=0, stride=1, bias=True):
    
        # Read parameters
        super().__init__()
        self.c_in = c_in
        self.c_out = c_out
        self.kernel_size = kernel_sz
        self.padding = padding
        self.stride = stride

        self.sparsity = cht_config.sparsity
        self.link_update_ratio = cht_config.link_update_ratio
        self.remove_method = cht_config.remove_method
        self.mwm_option = cht_config.mwm_option
        self.ds_option = cht_config.ds_option
        self.mwm_duration = cht_config.mwm_duration
        self.regrow_method = cht_config.regrow_method
        self.ch_method = cht_config.ch_method

        self.soft = cht_config.soft
        self.delta = cht_config.delta
        self.delta_max = cht_config.delta_max
        self.delta_d = cht_config.delta_d
        self.delta_remove = cht_config.delta_remove

        self.use_ss = cht_config.use_ss
        self.ss_sparsity_initial = cht_config.ss_sparsity_initial
        self.ss_k = cht_config.ss_k
        self.ss_duration = cht_config.ss_duration
        self.evolve_count = 0
        if self.use_ss and self.sparsity > 0.:
            self.sparsity_target = self.sparsity
            self.sparsity = self.ss_sparsity_initial

        self.init_method = cht_config.init_method
        self.percolation = cht_config.percolation
        self.regrow_zero = cht_config.regrow_zero

        # Initialize weight and bias
        weight = torch.empty(c_out, c_in, kernel_sz, kernel_sz)
        torch.nn.init.kaiming_normal_(weight, mode='fan_out', nonlinearity='relu')
        # torch.nn.init.kaiming_normal_(weight, mode='fan_in', nonlinearity='relu')
        if self.sparsity > 0.:
            weight /= math.sqrt(1 - self.sparsity)
        self.weight = nn.Parameter(weight)

        if bias:
            self.bias = nn.Parameter(torch.zeros(c_out))
        else:
            self.bias = None


        # Initialize constants
        self.num_zeros = int(self.sparsity * c_out * c_in)
        self.num_active = c_out * c_in - self.num_zeros
        self.num_update = int(self.link_update_ratio * self.num_active)
        print(f'[DEBUG] {self.sparsity = } / {self.link_update_ratio = }, '
              f'{self.num_zeros} zero, {self.num_active} active, {self.num_update} update')

        # Initialize mask
        mask = torch.zeros(c_out, c_in, dtype=torch.bool)
        if self.init_method == 'rand':
            rand_values = torch.rand_like(mask.flatten(), dtype=torch.float)
            _, indices = torch.topk(rand_values, self.num_active)
            mask.view(-1)[indices] = True
        elif self.init_method == 'dnm':
            dnm_args = SimpleNamespace(
                mirrored=False,
                random_rewiring=0.0,

                M=3,
                M_dist='fixed',
                gamma=1.0,

                gamma_dist='fixed',
                gamma_std=0.1,

                degree_dist='fixed',
                degree_std=1.0,

                synaptic_dist='fixed',
                synaptic_std=0.30,
                M_std=0.10
            ) 
            dnm_param_values = self._parse_dnm_param(getattr(cht_config, 'dnm_param', ''))
            allowed_dnm_keys = {
                'M_dist', 'degree_dist', 'gamma_dist'
            }
            for key, value in dnm_param_values.items():
                if key in allowed_dnm_keys:
                    setattr(dnm_args, key, value)
            print(f'M_dists: {getattr(dnm_args, "M_dist", None)}, degree_dists: {getattr(dnm_args, "degree_dist", None)}, gamma_dists: {getattr(dnm_args, "gamma_dist", None)}')
            mask = create_dendritic_sparse_scheduler_wrap(self.sparsity, mask, dnm_args).bool().contiguous()
        else:
            raise ValueError(f'Invalid init method: {self.init_method}')
        self.register_buffer('mask', mask)

        # ===== Contextual Modulation part =====
        # args: use_glia, glia_hiddensize, glia_nonlinear-('sigmoid', 'learnable_sigmoid'), glia_pooling_type-(None, 'avg', 'max')
        self.use_glia = cht_config.use_glia
        if self.use_glia:
            self.glia_hiddensize = cht_config.glia_hiddensize
            self.glia_nonlinear = cht_config.glia_nonlinear
            
            if self.glia_nonlinear == 'sigmoid':
                self.expert_nonlinear = nn.Sigmoid()  # 或和MLP一样配置
            if self.glia_nonlinear == 'learnable_sigmoid':
                self.expert_nonlinear = LearnableSigmoid()
            else:
                raise ValueError(f"Unknown nonlinear type: {self.glia_nonlinear}")

            self.glia_pooling_type = cht_config.glia_pooling_type

            if self.glia_pooling_type is None:
                pass
                # self.glia_flag = True
            else:
                if self.glia_pooling_type == 'avg':
                    self.glia_pooling = nn.AdaptiveAvgPool2d((1, 1))
                elif self.glia_pooling_type == 'max':
                    self.glia_pooling = nn.AdaptiveMaxPool2d((1, 1))
                else:
                    raise ValueError(f"Unknown pooling type: {self.glia_pooling_type}")
            
            self.glia_mlp = nn.Sequential(
                nn.Linear(self.c_in, self.glia_hiddensize),
                nn.SiLU(),
                nn.Linear(self.glia_hiddensize, self.c_out)
            )
            nn.init.kaiming_uniform_(self.glia_mlp[0].weight, a=math.sqrt(5))
            nn.init.kaiming_uniform_(self.glia_mlp[2].weight, a=math.sqrt(5))

        # ===== Sum Modulation part =====
        # args: use_lora, lora_hiddensize
        self.use_lora = cht_config.use_lora
        self.lora_hiddensize = cht_config.lora_hiddensize
        self.lora_loss_alignment = cht_config.lora_loss_alignment
        self.lora_activation = cht_config.lora_activation
        if self.use_lora:
            weight1 = torch.empty(self.lora_hiddensize, c_in, kernel_sz, kernel_sz)
            torch.nn.init.kaiming_normal_(weight1, mode='fan_out', nonlinearity='relu')
            self.lora_weight1 = nn.Parameter(weight1)  # [c_hidden, c_in, K, K]

            weight2 = torch.empty(c_out, self.lora_hiddensize, 1, 1)
            torch.nn.init.kaiming_normal_(weight2, mode='fan_out', nonlinearity='relu')
            self.lora_weight2 = nn.Parameter(weight2)  # [c_out, c_hidden, 1, 1]

            if self.lora_activation is not None:
                if self.lora_activation == 'relu':
                    self.lora_nonlinear = nn.ReLU()
                elif self.lora_activation == 'sigmoid':
                    self.lora_nonlinear = nn.Sigmoid()
                elif self.lora_activation == 'silu':
                    self.lora_nonlinear = nn.SiLU()
                else:
                    raise ValueError(f"Unknown lora activation type: {self.lora_activation}")

        # ===== SE (standard Squeeze-and-Excitation, input-oriented) part =====
        # args: use_se, se_reduction
        self.use_se = getattr(cht_config, 'use_se', False)
        if self.use_se:
            self.se_reduction = getattr(cht_config, 'se_reduction', 16)
            self.se_hiddensize = getattr(cht_config, 'se_hiddensize', 0)
            se_hidden = self.se_hiddensize if self.se_hiddensize and self.se_hiddensize > 0 else None
            self.se_block = SEBlock(self.c_in, reduction=self.se_reduction, hidden=se_hidden)

    def forward(self, x):
        # ===== SE (input-oriented) Modulation: recalibrate the conv input =====
        if self.use_se:
            x = self.se_block(x)

        masked_weight = self.weight * self.mask.view(self.c_out, self.c_in, 1, 1)
        if self.bias is not None:
            out = F.conv2d(x, masked_weight, self.bias, stride=self.stride, padding=self.padding)
        else:
            out = F.conv2d(x, masked_weight, stride=self.stride, padding=self.padding)

        # ===== Contextual Modulation =====
        if self.use_glia:
            if self.glia_pooling_type is None:
                pass
                # self.glia_input_size_0 = x.size(2) * x.size(3)  # H*W
                # self.glia_output_size_0 = 1
                # if self.glia_flag:
                #     self.glia_flag = False
                #     self.glia_mlp_0 = nn.Linear(self.glia_input_size_0, self.glia_output_size_0).to(x.device)
                #     nn.init.kaiming_uniform_(self.glia_mlp_0.weight, a=math.sqrt(5))
                # glia_input = x.view(x.size(0), x.size(1), -1)  # (B, C, H*W)
                # glia_input = self.glia_mlp_0(glia_input).squeeze(-1)  # (B, C_out)
            else:
                # pass
                glia_input = self.glia_pooling(x).view(x.size(0), -1)  # (B, C_out)
            glia_output = self.glia_mlp(glia_input) # (B, glia_output_size)
            glia_output = 2 * self.expert_nonlinear(glia_output)
            glia_output = glia_output.view(glia_output.size(0), glia_output.size(1), 1, 1)  # (B, C_out, 1, 1)
            out = out * glia_output

        if self.use_lora:
            lora_out = F.conv2d(x, self.lora_weight1, stride=self.stride, padding=self.padding)
            if self.lora_activation is not None:
                lora_out = self.lora_nonlinear(lora_out)
            lora_out = F.conv2d(lora_out, self.lora_weight2, stride=1, padding=0)
            if self.lora_loss_alignment:
                diff = (out-lora_out).view(out.size(0), -1)
                self.aloss = torch.norm(diff, p='fro', dim=1).mean() / diff.size(1)
            out = out + lora_out
        return out

    # def forward(self, x):
    #     W1 = self.weight
    #     W2 = self.weight.detach()
    #     masked_weight = self.weight * self.mask.view(self.c_out, self.c_in, 1, 1)
    #     masked_weight = W1 - W2 + masked_weight.detach()
    #     if self.bias is not None:
    #         out = F.conv2d(x, masked_weight, self.bias, stride=self.stride, padding=self.padding)
    #     else:
    #         out = F.conv2d(x, masked_weight, stride=self.stride, padding=self.padding)
    #     return out


    @torch.no_grad()
    def remove(self, momentum=None):
        self.evolve_count += 1
        if self.sparsity == 0. or self.link_update_ratio == 0.:
            return self.mask.sum().item(), self.mask.numel()

        self.num_update = int(self.link_update_ratio * self.num_active)
        self._ss_pending = None
        if self.use_ss and self.evolve_count < self.ss_duration:
            ind = -self.ss_k * (self.evolve_count - self.ss_duration / 2)
            ss_sparsity = self.ss_sparsity_initial + \
                (self.sparsity_target - self.ss_sparsity_initial) / (1 + math.e**ind)
            ss_num_zeros = int(ss_sparsity * self.c_out * self.c_in)
            ss_num_active = self.c_out * self.c_in - ss_num_zeros
            ss_num_update = int(self.link_update_ratio * ss_num_active)
            self.num_update = self.num_active - (ss_num_active - ss_num_update)
            self._ss_pending = (ss_sparsity, ss_num_zeros, ss_num_active, ss_num_update)

        self._last_remove_pos = self._remove(momentum)
        assert self.mask.sum().item() == self.num_active - self.num_update, \
            f'{self.mask.sum().item() = } != {self.num_active - self.num_update = }'

        return self.mask.sum().item(), self.mask.numel()


    @torch.no_grad()
    def regrow(self):
        if self.sparsity == 0. or self.link_update_ratio == 0.:
            return self.mask.sum().item(), self.mask.numel()

        if getattr(self, '_ss_pending', None) is not None:
            ss_sparsity, ss_num_zeros, ss_num_active, ss_num_update = self._ss_pending
            self.sparsity = ss_sparsity
            self.num_zeros = ss_num_zeros
            self.num_active = ss_num_active
            self.num_update = ss_num_update
            self._ss_pending = None

        # total_links = self.c_out * self.c_in
        # num_zeros_after_regrow = int(self.sparsity * total_links)
        # num_active_after_regrow = total_links - num_zeros_after_regrow
        # num_active_now = int(self.mask.sum().item())
        # self.num_update = num_active_after_regrow - num_active_now
        
        # if self.num_update == 0:  # for remove - regrow - perc - regrow loop
        #     return self.mask.sum().item(), self.mask.numel()

        regrow_pos = self._regrow()
        if self.regrow_zero:
            last_remove_pos = getattr(self, '_last_remove_pos', None)
            if last_remove_pos is None:
                zero_pos = regrow_pos
            else:
                zero_pos = regrow_pos & ~last_remove_pos
            if zero_pos.any():
                self.weight[zero_pos] = 0.
        assert self.mask.sum().item() == self.num_active, \
            f'{self.mask.sum().item() = } != {self.num_active = }'
        
        # update delta for softness
        if self.soft and self.delta < self.delta_max:
            self.delta += self.delta_d

        self._last_regrow_pos = regrow_pos

        return self.mask.sum().item(), self.mask.numel()


    # @torch.no_grad()
    # def evolve(self, momentum=None):
    #     self.remove(momentum)
    #     return self.regrow()

    @torch.no_grad()
    def evolve(self, momentum=None):
        if self.sparsity == 0. or self.link_update_ratio == 0.:
            return self.mask.sum().item(), self.mask.numel()
        
        # remove
        if self.use_ss and self.evolve_count < self.ss_duration:
            ind = -self.ss_k * (self.evolve_count - self.ss_duration / 2)
            self.evolve_count += 1
            ss_sparsity = self.ss_sparsity_initial + \
                (self.sparsity_target - self.ss_sparsity_initial) / (1 + math.e**ind)
            ss_num_zeros = int(ss_sparsity * self.c_out * self.c_in)
            ss_num_active = self.c_out * self.c_in - ss_num_zeros
            ss_num_update = int(self.link_update_ratio * ss_num_active)
            self.num_update = self.num_active - (ss_num_active - ss_num_update)

        remove_pos = self._remove(momentum)
        assert self.mask.sum().item() == self.num_active - self.num_update, \
            f'{self.mask.sum().item() = } != {self.num_active - self.num_update = }'
        
        # regrow
        if self.use_ss and self.evolve_count < self.ss_duration:
            self.sparsity = ss_sparsity
            self.num_zeros = ss_num_zeros
            self.num_active = ss_num_active
            self.num_update = ss_num_update

        regrow_pos = self._regrow()
        assert self.mask.sum().item() == self.num_active, \
            f'{self.mask.sum().item() = } != {self.num_active = }'
        
        # update delta for softness
        if self.soft and self.delta < self.delta_max:
            self.delta += self.delta_d
        
        return self.mask.sum().item(), self.mask.numel()
    

    def _remove(self, momentum=None):
        remove_pos = torch.zeros_like(self.mask, dtype=torch.bool)

        if self.remove_method == 'wm':
            avg_weight = self.weight.abs().mean(-1).mean(-1)
            if not self.soft:
                avg_weight.masked_fill_(~self.mask, torch.inf)
                _, indices = torch.topk(avg_weight.flatten(), k=self.num_update, largest=False)
                remove_pos.view(-1)[indices] = True
            else:
                indices = self._soft_select(
                    avg_weight, ~self.mask, self.num_active - self.num_update, self.delta_remove)
                remove_pos[:] = True
                remove_pos.view(-1)[indices] = False
                remove_pos[~self.mask] = False

        elif self.remove_method == 'var':
            weight_flatten = self.weight.flatten(2)
            var = weight_flatten.var(dim=2)
            if not self.soft:
                var.masked_fill_(~self.mask, torch.inf)
                _, indices = torch.topk(var.flatten(), k=self.num_update, largest=False)
                remove_pos.view(-1)[indices] = True
            else:
                indices = self._soft_select(
                    var, ~self.mask, self.num_active - self.num_update, self.delta_remove)
                remove_pos[:] = True
                remove_pos.view(-1)[indices] = False
                remove_pos[~self.mask] = False
        
        elif self.remove_method == 'mwm':
            assert momentum is not None
            assert self.soft is False or self.delta_remove == 1.

            # options = self.mwm_option.split('_')
            # if len(options) == 3:
            #     avg_weight = self.weight.abs().mean(-1).mean(-1)
            #     avg_momentum = momentum.abs().mean(-1).mean(-1)

            #     if options[0] == 'norm':
            #         avg_weight /= avg_weight.mean()
            #         avg_momentum /= avg_momentum.mean()
            #     elif options[0] == 'std':
            #         avg_weight = (avg_weight - avg_weight.mean()) / avg_weight.std()
            #         avg_momentum = (avg_momentum - avg_momentum.mean()) / avg_momentum.std()
            #     else:
            #         raise ValueError(f'Invalid mwm option: {self.mwm_option}')
            
            #     mwm_duration = int(options[2])
            #     if self.evolve_count >= mwm_duration:
            #         scores = avg_weight
            #     else:
            #         if options[1] == 'linear':
            #             alpha = self.evolve_count / mwm_duration
            #             scores = avg_weight * alpha + avg_momentum * (1 - alpha)
            #         elif options[1] == 'sigmoid':
            #             ind = -6 * (self.evolve_count - mwm_duration / 2)
            #             alpha = 1 / (1 + math.e**ind)
            #             scores = avg_weight * alpha + avg_momentum * (1 - alpha)
            #         else:
            #             raise ValueError(f'Invalid mwm option: {self.mwm_option}')
            # else:
            # norm, fixed ratio
            avg_weight = self.weight.abs().mean(-1).mean(-1)
            avg_momentum = momentum.abs().mean(-1).mean(-1)
            avg_weight /= avg_weight.mean()
            avg_momentum /= avg_momentum.mean()

            if self.mwm_option.endswith('-grad'):
                option = self.mwm_option.split('-grad')[0]
            else:
                option = self.mwm_option

            if option == 'b1':
                scores = avg_momentum
            elif option == 'b2':
                scores = avg_weight + avg_momentum
            elif option == 'b3':
                scores = avg_weight * avg_momentum
            elif option == 'b4':
                scores = avg_weight * torch.max(avg_weight, avg_momentum)
            elif option == 'b5':
                scores = avg_weight ** (1/2 + avg_momentum / (1 + avg_momentum))
            elif option == 'b6':
                scores = avg_weight ** (1 + avg_momentum / (1 + avg_momentum))
            elif option == 'b7':
                scores = (avg_weight + 1) ** (1/2 + avg_momentum / (1 + avg_momentum))
            elif option == 'b8':
                scores = (avg_weight + 1) ** (1 + avg_momentum / (1 + avg_momentum))
            elif option == 'b9':
                scores = avg_weight ** (2 - avg_momentum / (1 + avg_momentum))
            elif option == 'b10':
                alpha = self.evolve_count / self.mwm_duration
                alpha = min(alpha, 1.0)
                scores = (avg_weight ** alpha) * (torch.max(avg_weight, avg_momentum) ** (1 - alpha))
            elif option == 'b11':
                ind = -6 * (self.evolve_count - self.mwm_duration / 2)
                alpha = 1 / (1 + math.e**ind)
                scores = (avg_weight ** alpha) * (torch.max(avg_weight, avg_momentum) ** (1 - alpha))
            elif option == 'b12':
                scores = avg_momentum  # G is passed in rather than M for b12, from trainer.py
            elif option == 'b13':
                pass
            elif option == 'b14':
                pass
            elif option == 'linear_sum':
                alpha = self.evolve_count / self.mwm_duration
                alpha = min(alpha, 1.0)
                scores = avg_weight * alpha + avg_momentum * (1 - alpha)
            elif option == 'sigmoid_sum':
                ind = -6 * (self.evolve_count - self.mwm_duration / 2)
                alpha = 1 / (1 + math.e**ind)
                scores = avg_weight * alpha + avg_momentum * (1 - alpha)
            else:
                raise ValueError(f'Invalid mwm option: {self.mwm_option}')

            scores.masked_fill_(~self.mask, torch.inf)
            _, indices = torch.topk(scores.flatten(), k=self.num_update, largest=False)
            remove_pos.view(-1)[indices] = True

        else:
            raise ValueError(f'Invalid remove method: {self.remove_method}')
        
        self.mask[remove_pos] = False
        return remove_pos


    def _regrow(self):
        regrow_pos = torch.zeros_like(self.mask, dtype=torch.bool)

        if self.regrow_method == 'rand':
            rand_values = torch.rand_like(self.mask.flatten(), dtype=torch.float)
            rand_values *= ~self.mask.flatten()
            _, indices = torch.topk(rand_values, k=self.num_update)
            regrow_pos.view(-1)[indices] = True
        elif self.regrow_method == 'L3n':
            regrow_pos = self._get_L3n_regrow_pos()
        elif self.regrow_method == 'degree_sum':
            regrow_pos = self._get_new_regrow_pos(self.ds_option)
        else:
            raise ValueError(f'Invalid regrow method: {self.regrow_method}')

        self.mask[regrow_pos] = True
        return regrow_pos


    def _get_L3n_regrow_pos(self):
        regrow_pos = torch.zeros_like(self.mask, dtype=torch.bool)

        am = self.mask.clone()

        DTPATHS1 = am.float()
        TDPATHS1 = DTPATHS1.transpose(1, 0)
        DDPATHS2 = torch.matmul(DTPATHS1, TDPATHS1)
        TTPATHS2 = torch.matmul(TDPATHS1, DTPATHS1)

        BDDPATHS2 = DDPATHS2 != 0
        BTTPATHS2 = TTPATHS2 != 0
        elcl_DT = (torch.sum(DTPATHS1, dim=1) - DDPATHS2) * BDDPATHS2
        elcl_TD = (torch.sum(TDPATHS1, dim=1) - TTPATHS2) * BTTPATHS2

        elcl_DT[elcl_DT == 0] = 1
        elcl_TD[elcl_TD == 0] = 1
        elcl_DT -= 1
        elcl_TD -= 1
        # CH3 branch in original code
        if self.ch_method == 'CH3':
            elcl_DT = 1 / (elcl_DT + 1) * BDDPATHS2
            elcl_TD = 1 / (elcl_TD + 1) * BTTPATHS2
        elif self.ch_method == 'CH2':
            elcl_DT = 1 / (elcl_DT + 1) * (DDPATHS2 + BDDPATHS2)
            elcl_TD = 1 / (elcl_TD + 1) * (TTPATHS2 + BTTPATHS2)
        elif self.ch_method == 'CH3.1':
            elcl_DT = 1 / ((elcl_DT + 1) ** (1 + elcl_DT / (elcl_DT + 1))) * (DDPATHS2 + BDDPATHS2)
            elcl_TD = 1 / ((elcl_TD + 1) ** (1 + elcl_TD / (elcl_TD + 1))) * (TTPATHS2 + BTTPATHS2)
        else:
            raise NotImplementedError

        elcl_DT = torch.matmul(elcl_DT, DTPATHS1)
        elcl_TD = torch.matmul(elcl_TD, TDPATHS1)

        scores = elcl_DT + elcl_TD.T
        if not self.soft:
            scores[self.mask.flatten(1)] = -1
            _, indices = torch.topk(scores.flatten(), k=self.num_update)
            regrow_pos.view(-1)[indices] = True
        else:
            indices = self._soft_select(
                scores, self.mask, self.num_update, self.delta)
            regrow_pos.view(-1)[indices] = True

        return regrow_pos

    def _get_new_regrow_pos(self, option):
        regrow_pos = torch.zeros_like(self.mask, dtype=torch.bool)

        am = self.mask.clone()

        DTPATHS1 = am.float()
        TDPATHS1 = DTPATHS1.transpose(1, 0)
        scores = self._get_legacy_degree_scores(DTPATHS1, TDPATHS1, option)
        if not self.soft:
            scores[self.mask.flatten(1)] = -1
            _, indices = torch.topk(scores.flatten(), k=self.num_update)
            regrow_pos.view(-1)[indices] = True
        else:
            indices = self._soft_select(
                scores, self.mask, self.num_update, self.delta)
            regrow_pos.view(-1)[indices] = True

        return regrow_pos
    

    def _soft_select(self, scores, omitted_pos, num, delta):
        if delta < 0.95:
            exp = delta / (1 - delta)
            scores **= exp
            scores += 1e-6
            scores[omitted_pos] = 0.
            try:
                indices = torch.multinomial(scores.flatten(), num, replacement=False)
            except RuntimeError as e:
                print(f'[ERROR] at {delta = }')
                raise e
        else:
            scores[omitted_pos] = -1
            _, indices = torch.topk(scores.flatten(), k=num)
        return indices

    def _get_legacy_degree_scores(self, dtpaths1: torch.Tensor, tdpaths1: torch.Tensor, option: str) -> torch.Tensor:
        """Direct CH3-equivalent degree score used by the current spatial legacy approximation.

        For the current chunk_size=1 CH3 path, the existing diagonal-only logic collapses to
        scores_one_k[i, p] = row_degree(i) + col_degree(p). Expose that form directly so we can
        compare it against the legacy implementation without the intermediate reciprocal algebra.
        """
        row_degree = torch.sum(dtpaths1, dim=-1, dtype=torch.float32)
        col_degree = torch.sum(tdpaths1, dim=-1, dtype=torch.float32)

        if option == "sum":
            return row_degree.unsqueeze(-1) + col_degree.unsqueeze(1)
        elif option == "prod":
            return row_degree.unsqueeze(-1) * col_degree.unsqueeze(1)
        elif option == "inverse_sum":
            return (1 / (row_degree.unsqueeze(-1))) + (1 / (col_degree.unsqueeze(1)))
        elif option == "inverse_prod":
            return (1 / (row_degree.unsqueeze(-1))) * (1 / (col_degree.unsqueeze(1)))
        elif option == "inverse_sum_i":
            return (1 / (row_degree.unsqueeze(-1)+1)) + (1 / (col_degree.unsqueeze(1)+1))
        elif option == "inverse_prod_i":
            return (1 / (row_degree.unsqueeze(-1)+1)) * (1 / (col_degree.unsqueeze(1)+1))
        else:
            raise ValueError(f"Unknown option {option} for legacy degree scores")
