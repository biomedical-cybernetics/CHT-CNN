import torch
import torch.nn as nn
import torch.distributed as dist
from copy import deepcopy

from cht_layer_ch import CHTConfig, Conv2d_CHT
# from cht_mlp.dst_scheduler import DSTScheduler, DSTArgs


class BaseCHTModel(nn.Module):
    """
    Base class for all CHT models.
    Provides common functionality and default implementations.
    """
    
    def __init__(self, cht_config: CHTConfig):
        super(BaseCHTModel, self).__init__()
        self.cht_config = cht_config
        self.mlp_scheduler = None
    
    def forward(self, x):
        """
        Forward pass. Must be implemented by subclasses.
        """
        raise NotImplementedError("Subclasses must implement forward method")
    
    def evolve(self, weight_momentum_by_param=None):
        num_active, num_all = 0, 0
        for module in self.modules():
            if isinstance(module, Conv2d_CHT):

                momentum = None
                if weight_momentum_by_param is not None:
                    momentum = weight_momentum_by_param.get(module.weight)
                    if self.cht_config.remove_method == 'mwm':
                        assert momentum is not None

                result = module.evolve(momentum)
                if result is not None:
                    n_active, n_all = result
                    num_active += n_active
                    num_all += n_all
        
        return num_active, num_all

    @torch.no_grad()
    def sync_masks(self, src=0):
        """Broadcast every Conv2d_CHT layer's mask / weight / evolve-state from
        rank ``src`` to all other ranks so that every rank shares an identical
        sparse topology.

        In distributed (DDP) training the (stochastic) evolution is computed on
        rank ``src`` only; this method propagates the result to the remaining
        ranks. Without it each rank would evolve a *different* mask (regrow uses
        ``torch.rand`` / ``torch.multinomial``), silently training divergent
        models and eventually letting one rank raise (an ``assert`` or a
        ``multinomial`` ``RuntimeError``) while the others block forever on the
        next collective -> NCCL timeout.
        """
        if not dist.is_initialized():
            return

        device = next(self.parameters()).device
        for module in self.modules():
            if not isinstance(module, Conv2d_CHT):
                continue

            # mask (bool buffer, static shape) and weight (regrow may zero it out
            # on rank ``src`` only, so it must be synced as well).
            dist.broadcast(module.mask, src=src)
            dist.broadcast(module.weight.data, src=src)

            # Scalar evolve state so bookkeeping stays consistent across ranks.
            state = torch.tensor(
                [
                    module.num_active,
                    module.num_zeros,
                    module.num_update,
                    module.evolve_count,
                    module.sparsity,
                    module.delta,
                ],
                device=device,
                dtype=torch.float64,
            )
            dist.broadcast(state, src=src)
            module.num_active = int(state[0].item())
            module.num_zeros = int(state[1].item())
            module.num_update = int(state[2].item())
            module.evolve_count = int(state[3].item())
            module.sparsity = state[4].item()
            module.delta = state[5].item()

    def remove(self, weight_momentum_by_param=None):
        """
        Remove links for all Conv2d_CHT layers and aggregate counts.
        Returns (num_active, num_all).

        Args:
            weight_momentum_by_param: Optional mapping ``nn.Parameter -> Tensor``
                (same shape as that parameter). For each ``Conv2d_CHT``, the tensor
                for ``module.weight`` is passed to ``module.remove(momentum=...)``.
        """
        
        num_active, num_all = 0, 0
        for module in self.modules():
            if isinstance(module, Conv2d_CHT):
                momentum = None
                if weight_momentum_by_param is not None:
                    momentum = weight_momentum_by_param.get(module.weight)
                    if self.cht_config.remove_method == 'mwm':
                        assert momentum is not None
                n_active, n_all = module.remove(momentum)
                num_active += n_active
                num_all += n_all
        
        return num_active, num_all

    def regrow(self):
        """
        Regrow links for all Conv2d_CHT layers and aggregate counts.
        Returns (num_active, num_all).
        """
        num_active, num_all = 0, 0
        for module in self.modules():
            if isinstance(module, Conv2d_CHT):
                n_active, n_all = module.regrow()
                num_active += n_active
                num_all += n_all

        return num_active, num_all
    
    def get_weight_mask_list(self):
        """
        Build mask pairs for optimizer momentum masking.

        Returns:
            List[Tuple[torch.nn.Parameter, torch.Tensor]]:
                Each element is (param, mask) where `param` is the exact
                Parameter object used by the optimizer, and `mask` is a tensor
                broadcastable to the momentum buffer shape of that param.
        """
        weight_mask_list = []

        for module in self.modules():
            if not isinstance(module, Conv2d_CHT):
                continue

            weight = getattr(module, 'weight', None)
            mask = getattr(module, 'mask', None)
            if weight is None or mask is None:
                continue

            weight_mask_list.append((weight, mask))

        return weight_mask_list
    
    @torch.no_grad()
    def percolate(self, verbose=False):
        """
        Chained mask percolation across Conv2d_CHT layers (in ``modules()`` order).

        Mask shape is [channel_out, channel_in] on each layer (see Conv2d_CHT).

        Forward sweep: if layer i has an output row m (among linked channels) that
        is all False, layer i+1's column m is set to False.

        Backward sweep: if layer i has an input column m (among linked channels)
        that is all False, layer i-1's row m is set to False.

        Args:
            verbose: If True, print per-layer sparsity after percolation.
        """
        print(f'Percolating...')
        cht_layers = [m for m in self.modules() if isinstance(m, Conv2d_CHT)]
        if len(cht_layers) <= 1:
            return

        # Forward: dead output rows -> mask off matching input columns on next layer
        # Skip the first layer
        for i in range(1, len(cht_layers) - 1):
            mask_i = cht_layers[i].mask
            mask_next = cht_layers[i + 1].mask
            assert mask_i.shape[0] == mask_next.shape[1], \
                f'{mask_i.shape[0] = } != {mask_next.shape[1] = } in percolate()'
            dead_out = ~mask_i.any(dim=1)
            mask_next[:, dead_out] = False

        # Backward: dead input columns -> mask off matching output rows on prev layer
        # Skip the last layer
        for i in range(len(cht_layers) - 1, 1, -1):
            mask_i = cht_layers[i].mask
            mask_prev = cht_layers[i - 1].mask
            assert mask_i.shape[1] == mask_prev.shape[0], \
                f'{mask_i.shape[1] = } != {mask_prev.shape[0] = } in percolate()'
            dead_in = ~mask_i.any(dim=0)
            mask_prev[dead_in, :] = False

        # # Write back: keep counters in sync with mask after percolation (no scheduled sparsity).
        # for m in cht_layers:
        #     assert not m.use_ss, 'percolate() requires Conv2d_CHT.use_ss=False'
        #     total_links = m.c_out * m.c_in
        #     num_active = int(m.mask.sum().item())
        #     m.num_active = num_active
        #     m.num_zeros = total_links - num_active
        #     m.sparsity = m.num_zeros / total_links if total_links else 0.0
        #     m.num_update = int(m.link_update_ratio * m.num_active)

        if verbose:
            layer_sparsity_pct = [f'{100.0 * float(m.sparsity):.2f}%' for m in cht_layers]
            print(f'[percolate] sparsity per Conv2d_CHT layer ({len(cht_layers)}): {layer_sparsity_pct}')

    # ------ sparse MLP ------
    
    def init_mlp_scheduler(self, len_train_loader, num_epochs, dataset, batch_size):
        if self.cht_config.mlp_sparsity == 0.:
            return
        raise NotImplementedError

    def _init_mlp_scheduler(self, mlp_model, len_train_loader, num_epochs, dataset, batch_size):
        if self.cht_config.mlp_sparsity > 0.:
            args = DSTArgs()

            # ["random", "gradient", "CH3_L3n_soft", "CH3_L3p_soft", "CH2_L3n_soft", "CH2_L3p_soft", "CH3.1_L3n_soft", "CH3.1_L3p_soft"]:
            # if self.cht_config.regrow_method == 'L3n':
            #     if self.cht_config.ch_method == 'CH3':
            #         mlp_regrow_method = 'CH3_L3n'
            #     elif self.cht_config.ch_method == 'CH2':
            #         mlp_regrow_method = 'CH2_L3n'
            #     elif self.cht_config.ch_method == 'CH3.1':
            #         mlp_regrow_method = 'CH3.1_L3n'
            #     else:
            #         raise NotImplementedError
            #     if self.cht_config.soft:
            #         mlp_regrow_method += '_soft'

            # elif self.cht_config.regrow_method == 'rand':
            #     mlp_regrow_method = 'random'
            # else:
            #     raise NotImplementedError
            mlp_regrow_method = 'CH2_L3n_soft'
            
            args.set_custom_params(
                regrow_method=mlp_regrow_method,
                remove_method='weight_magnitude',
                dataset=dataset,
                batch_size=batch_size
            )

            self.mlp_scheduler = DSTScheduler(
                mlp_model,
                1 - self.cht_config.mlp_sparsity,
                alpha=args.zeta,
                delta=args.update_interval * len_train_loader,
                static_topo=False,
                T_end=num_epochs * len_train_loader,
                ignore_linear_layers=False,
                grad_accumulation_n=1,
                args=args
            )
            print('[INFO] MLP scheduler initialized')
    
    # Should be called before optimizer.step() in the training loop.
    def call_mlp_scheduler(self):
        if self.cht_config.mlp_sparsity > 0.:
            assert self.mlp_scheduler is not None, \
                'Sparse MLP is used but the scheduler is not initialized'
            self.mlp_scheduler()

    # Should be called after optimizer.step() in the training loop.
    def mlp_wrapped_step(self):
        if self.cht_config.mlp_sparsity > 0.:
            assert self.mlp_scheduler is not None, \
                'Sparse MLP is used but the scheduler is not initialized'
            self.mlp_scheduler.wrapped_step()


class VGG16_CIFAR_BN(BaseCHTModel):

    def __init__(self, cht_config: CHTConfig, num_classes):
        super(VGG16_CIFAR_BN, self).__init__(cht_config)
        self.num_classes = num_classes

        self.features = nn.Sequential(
            # Block 1: 2 conv layers
            Conv2d_CHT(3, 64, 3, cht_config, padding=1),
            # nn.Conv2d(3, 64, 3, padding=1),  # TODO: skip
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            Conv2d_CHT(64, 64, 3, cht_config, padding=1),
            # nn.Conv2d(64, 64, 3, padding=1),  # TODO: skip
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 32x32 -> 16x16

            # Block 2: 2 conv layers
            Conv2d_CHT(64, 128, 3, cht_config, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            Conv2d_CHT(128, 128, 3, cht_config, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 16x16 -> 8x8

            # Block 3: 3 conv layers
            Conv2d_CHT(128, 256, 3, cht_config, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            Conv2d_CHT(256, 256, 3, cht_config, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            Conv2d_CHT(256, 256, 3, cht_config, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 8x8 -> 4x4

            # Block 4: 3 conv layers
            Conv2d_CHT(256, 512, 3, cht_config, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            Conv2d_CHT(512, 512, 3, cht_config, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            Conv2d_CHT(512, 512, 3, cht_config, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 4x4 -> 2x2

            # Block 5: 3 conv layers
            Conv2d_CHT(512, 512, 3, cht_config, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            Conv2d_CHT(512, 512, 3, cht_config, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            Conv2d_CHT(512, 512, 3, cht_config, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # 2x2 -> 1x1
        )

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Linear(512 * 1 * 1, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
        )
        self.last_layer = nn.Linear(512, num_classes)

        self._initialize_linear_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, start_dim=1)
        x = self.classifier(x)
        x = self.last_layer(x)
        
        return x

    def _initialize_linear_weights(self):
        for m in self.modules():
            if isinstance(m, Conv2d_CHT) or isinstance(m, nn.Conv2d):
                pass
                # nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                # if m.bias is not None:
                #     nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
    
    def init_mlp_scheduler(self, len_train_loader, num_epochs, dataset, batch_size):
        if self.cht_config.mlp_sparsity == 0.:
            return
        self._init_mlp_scheduler(self.classifier, len_train_loader, num_epochs, dataset, batch_size)


# ------ ResNet ------

class ResNetBasicBlock(nn.Module):
    """
    Basic ResNet block with CHT convolutions (used in ResNet18/34)
    """
    def __init__(self, in_channels, out_channels, cht_config: CHTConfig, expansion=1, stride=1, downsample=None):
        super(ResNetBasicBlock, self).__init__()
        
        self.expansion = expansion
        
        self.conv1 = Conv2d_CHT(in_channels, out_channels, 3, cht_config, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = Conv2d_CHT(out_channels, out_channels, 3, cht_config, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        out = self.relu(out)
        
        return out


class ResNetBottleneck(nn.Module):
    """
    Bottleneck ResNet block with CHT convolutions
    """
    def __init__(self, in_channels, out_channels, cht_config: CHTConfig, expansion=4, stride=1, downsample=None):
        super(ResNetBottleneck, self).__init__()
        
        self.expansion = expansion
        # out_channels is the expanded channels (base_channels * expansion)
        base_channels = out_channels // expansion
        width = base_channels

        # thin_cht_config = deepcopy(cht_config)
        # thin_cht_config.zone_sz = cht_config.zone_sz * 8
        
        self.conv1 = Conv2d_CHT(in_channels, width, 1, cht_config)
        self.bn1 = nn.BatchNorm2d(width)
        self.conv2 = Conv2d_CHT(width, width, 3, cht_config, stride=stride, padding=1)
        self.bn2 = nn.BatchNorm2d(width)
        self.conv3 = Conv2d_CHT(width, out_channels, 1, cht_config)
        self.bn3 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.bn3(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
            
        out += identity
        out = self.relu(out)
        
        return out


class ResNet(BaseCHTModel):
    """
    ResNet model with CHT convolutions
    """
    def __init__(self, cht_config: CHTConfig, block, layers, expansion=1, num_classes=1000):
        super(ResNet, self).__init__(cht_config)
        self.num_classes = num_classes
        self.expansion = expansion
        
        self.in_channels = 64
        # self.conv1 = Conv2d_CHT(3, 64, 7, cht_config, stride=2, padding=3)
        self.conv1 = Conv2d_CHT(3, 64, 3, cht_config, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        self.layer1 = self._make_layer(block, 64, layers[0], cht_config)
        self.layer2 = self._make_layer(block, 128, layers[1], cht_config, stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], cht_config, stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], cht_config, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * expansion, num_classes)
        
        # self._initialize_weights()
        
    def _make_layer(self, block, base_channels, blocks, cht_config, stride=1):
        downsample = None
        out_channels = base_channels * self.expansion
        
        # thin_cht_config = deepcopy(cht_config)
        # thin_cht_config.zone_sz = cht_config.zone_sz * 8
        
        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                # Conv2d_CHT(self.in_channels, out_channels, 1, thin_cht_config, stride=stride, bias=False),
                nn.Conv2d(self.in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
            
        layers = []
        layers.append(block(self.in_channels, out_channels, cht_config, self.expansion, stride, downsample))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels, cht_config, self.expansion))
            
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # x = self.maxpool(x)
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x
    
    # def _initialize_weights(self):
    #     for m in self.modules():
    #         if isinstance(m, Conv2d_CHT):
    #             nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    #         elif isinstance(m, nn.BatchNorm2d):
    #             nn.init.constant_(m.weight, 1)
    #             nn.init.constant_(m.bias, 0)
    #         elif isinstance(m, nn.Linear):
    #             nn.init.normal_(m.weight, 0, 0.01)
    #             nn.init.constant_(m.bias, 0)
        
    #     # Zero-initialize the last BN in each residual branch,
    #     # so that the residual branch starts with zeros, and each residual block behaves like an identity.
    #     # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
    #     for m in self.modules():
    #         if isinstance(m, ResNetBottleneck):
    #             nn.init.constant_(m.bn3.weight, 0)
    #         elif isinstance(m, ResNetBasicBlock):
    #             nn.init.constant_(m.bn2.weight, 0)


class ResNet18(BaseCHTModel):
    """
    ResNet-18 model with CHT convolutions
    """
    def __init__(self, cht_config: CHTConfig, num_classes=1000):
        super(ResNet18, self).__init__(cht_config)
        self.num_classes = num_classes
        
        self.resnet = ResNet(
            cht_config, ResNetBasicBlock, [2, 2, 2, 2], expansion=1, num_classes=num_classes)
        
    def forward(self, x):
        return self.resnet(x)
    
    def evolve(self, weight_momentum_by_param=None):
        return self.resnet.evolve(weight_momentum_by_param)
    
    def init_mlp_scheduler(self, len_train_loader, num_epochs, dataset, batch_size):
        if self.cht_config.mlp_sparsity == 0.:
            return
        self._init_mlp_scheduler(self.resnet.fc, len_train_loader, num_epochs, dataset, batch_size)


class ResNet50(BaseCHTModel):
    """
    ResNet-50 model with CHT convolutions
    """
    def __init__(self, cht_config: CHTConfig, num_classes=1000):
        super(ResNet50, self).__init__(cht_config)
        self.num_classes = num_classes
        
        self.resnet = ResNet(
            cht_config, ResNetBottleneck, [3, 4, 6, 3], expansion=4, num_classes=num_classes)
        
    def forward(self, x):
        return self.resnet(x)
    
    def evolve(self, weight_momentum_by_param=None):
        return self.resnet.evolve(weight_momentum_by_param)


class ResNet152(BaseCHTModel):
    """
    ResNet-152 model with CHT convolutions
    """
    def __init__(self, cht_config: CHTConfig, num_classes=1000):
        super(ResNet152, self).__init__(cht_config)
        self.num_classes = num_classes
        
        self.resnet = ResNet(cht_config, ResNetBottleneck, [3, 8, 36, 3], expansion=4, num_classes=num_classes)
        
    def forward(self, x):
        return self.resnet(x)
    
    def evolve(self, weight_momentum_by_param=None):
        return self.resnet.evolve(weight_momentum_by_param)


class ResNet_CIFAR(BaseCHTModel):
    """
    ResNet model optimized for CIFAR datasets (32x32 input)
    """
    def __init__(self, cht_config: CHTConfig, block, layers, expansion=1, num_classes=10):
        super(ResNet_CIFAR, self).__init__(cht_config)
        self.num_classes = num_classes
        self.expansion = expansion
        
        self.in_channels = 64
        # Use 3x3 conv instead of 7x7 for CIFAR
        self.conv1 = Conv2d_CHT(3, 64, 3, cht_config, stride=1, padding=1)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        # Remove maxpool for CIFAR to preserve spatial dimensions
        
        self.layer1 = self._make_layer(block, 64, layers[0], cht_config)
        self.layer2 = self._make_layer(block, 128, layers[1], cht_config, stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], cht_config, stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], cht_config, stride=2)
        
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * expansion, num_classes)
        
        self._initialize_weights()
        
    def _make_layer(self, block, base_channels, blocks, cht_config, stride=1):
        downsample = None
        out_channels = base_channels * self.expansion
        
        thin_cht_config = deepcopy(cht_config)
        thin_cht_config.zone_sz = cht_config.zone_sz * 8

        if stride != 1 or self.in_channels != out_channels:
            downsample = nn.Sequential(
                Conv2d_CHT(self.in_channels, out_channels, 1, thin_cht_config, stride=stride),
                nn.BatchNorm2d(out_channels),
            )
            
        layers = []
        layers.append(block(self.in_channels, out_channels, cht_config, self.expansion, stride, downsample))
        self.in_channels = out_channels
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels, cht_config, self.expansion))
            
        return nn.Sequential(*layers)
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        # No maxpool for CIFAR
        
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        
        return x
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, Conv2d_CHT):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)
        
        # Zero-initialize the last BN in each residual branch,
        # so that the residual branch starts with zeros, and each residual block behaves like an identity.
        # This improves the model by 0.2~0.3% according to https://arxiv.org/abs/1706.02677
        for m in self.modules():
            if isinstance(m, ResNetBottleneck):
                nn.init.constant_(m.bn3.weight, 0)
            elif isinstance(m, ResNetBasicBlock):
                nn.init.constant_(m.bn2.weight, 0)


class ResNet50_CIFAR(BaseCHTModel):
    """
    ResNet-50 model optimized for CIFAR datasets (32x32 input)
    Uses 3x3 initial convolution instead of 7x7, and no maxpool
    """
    def __init__(self, cht_config: CHTConfig, num_classes=10):
        super(ResNet50_CIFAR, self).__init__(cht_config)
        self.num_classes = num_classes
        
        self.resnet = ResNet_CIFAR(cht_config, ResNetBottleneck, [3, 4, 6, 3], expansion=4, num_classes=num_classes)
        
    def forward(self, x):
        return self.resnet(x)
    
    def evolve(self, weight_momentum_by_param=None):
        return self.resnet.evolve(weight_momentum_by_param)
