# -*- coding:utf-8 -*-
import torch
from torch import nn
from torch.nn import functional as F
from thop import profile
import torchsummary

class Spatial_Enhance_Module(nn.Module):
    def __init__(self, in_channels, inter_channels=None, size=None):
        """Implementation of SAEM: Spatial Enhancement Module
        args:
            in_channels: original channel size
            inter_channels: channel size inside the block if not specifed reduced to half
        """
        super(Spatial_Enhance_Module, self).__init__()

        self.in_channels = in_channels
        self.inter_channels = inter_channels

        # the channel size is reduced to half inside the block
        if self.inter_channels is None:
            self.inter_channels = in_channels // 2
            if self.inter_channels == 0:
                self.inter_channels = 1

        # dimension == 2
        conv_nd = nn.Conv2d
        # max_pool_layer = nn.MaxPool2d(kernel_size=(2, 2))
        bn = nn.BatchNorm2d

        self.g = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1)
        self.W_z = nn.Sequential(
            conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1),
            bn(self.in_channels)
        )

        # define Transformation 1 and 2
        self.T1 = nn.Sequential(
            conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1),
            bn(self.inter_channels),
            nn.Sigmoid()
        )
        self.T2 = nn.Sequential(
            conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1),
            bn(self.inter_channels),
            nn.Sigmoid()
        )

        self.dim_reduce = nn.Sequential(
            nn.Conv1d(
                in_channels=size * size,
                out_channels=1,
                kernel_size=1,
                bias=False,
            ),
        )

    def forward(self, x1, x2):
        """
        args
            x: (N, C, H, W)
        """

        batch_size = x1.size(0)

        t1 = self.T1(x1).view(batch_size, self.inter_channels, -1)
        t2 = self.T2(x2).view(batch_size, self.inter_channels, -1)
        t1 = t1.permute(0, 2, 1)
        Affinity_M = torch.matmul(t1, t2)

        Affinity_M = Affinity_M.permute(0, 2, 1)  # B*HW*TF --> B*TF*HW
        Affinity_M = self.dim_reduce(Affinity_M)  # B*1*HW
        Affinity_M = Affinity_M.view(batch_size, 1, x1.size(2), x1.size(3))   # B*1*H*W

        x1 = x1 * Affinity_M.expand_as(x1)

        return x1


class Spectral_Enhance_Module(nn.Module):
    def __init__(self, in_channels, in_channels2, inter_channels=None, inter_channels2=None):
        """Implementation of SEEM: Spectral Enhancement Module
        args:
            in_channels: original channel size
            inter_channels: channel size inside the block
        """
        super(Spectral_Enhance_Module, self).__init__()

        self.in_channels = in_channels
        self.inter_channels = inter_channels
        self.in_channels2 = in_channels2
        self.inter_channels2 = inter_channels2

        if self.inter_channels is None:
            self.inter_channels = in_channels
            if self.inter_channels == 0:
                self.inter_channels = 1
        if self.inter_channels2 is None:
            self.inter_channels2 = in_channels2
            if self.inter_channels2 == 0:
                self.inter_channels2 = 1

        # dimension == 2
        conv_nd = nn.Conv2d
        # max_pool_layer = nn.MaxPool2d(kernel_size=(2, 2))
        bn = nn.BatchNorm2d

        self.g = conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1)
        self.W_z = nn.Sequential(
            conv_nd(in_channels=self.inter_channels, out_channels=self.in_channels, kernel_size=1),
            bn(self.in_channels)
        )

        # define Transformation 1 and 2
        self.T1 = nn.Sequential(
            conv_nd(in_channels=self.in_channels, out_channels=self.inter_channels, kernel_size=1),
            # nn.MaxPool2d(kernel_size=2, stride=2, padding=1),
            bn(self.inter_channels),
            nn.Sigmoid()
        )
        self.T2 = nn.Sequential(
            conv_nd(in_channels=self.in_channels2, out_channels=self.inter_channels2, kernel_size=1),
            # nn.MaxPool2d(kernel_size=2, stride=2, padding=1),
            bn(self.inter_channels2),
            nn.Sigmoid()
        )

        self.dim_reduce = nn.Sequential(
            nn.Conv1d(
                in_channels=self.in_channels2,
                out_channels=1,
                kernel_size=1,
                bias=False,
            )
        )

    def forward(self, x1, x2):
        """
        args
            x: (N, C, H, W)
        """

        batch_size = x1.size(0)

        t1 = self.T1(x1).view(batch_size, self.inter_channels, -1)
        t2 = self.T2(x2).view(batch_size, self.inter_channels2, -1)
        t2 = t2.permute(0, 2, 1)
        Affinity_M = torch.matmul(t1, t2)

        Affinity_M = Affinity_M.permute(0, 2, 1)  # B*C1*C2 --> B*C2*C1
        Affinity_M = self.dim_reduce(Affinity_M)  # B*1*C1
        Affinity_M = Affinity_M.view(batch_size, x1.size(1), 1, 1)  # B*C1*1*1

        x1 = x1 * Affinity_M.expand_as(x1)

        return x1

class conv_bn_relu(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride=1,
                 padding=0, dilation=1, groups=1, bias=True):
        super(conv_bn_relu, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride,
                 padding, dilation, groups, bias)
        self.bn = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU()
    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = self.activation(out)

        return out


class AdaptiveCrossModalResidualSkip(nn.Module):
    """Bidirectional gated residual exchange between HSI and LiDAR streams.

    The projections preserve each stream's native channel count.  A gate may
    collapse to zero, so this block can learn not to inject an unhelpful
    modality at a particular hierarchy level.
    """
    def __init__(self, hsi_channels, lidar_channels):
        super().__init__()
        self.lidar_to_hsi = nn.Conv2d(lidar_channels, hsi_channels, kernel_size=1, bias=False)
        self.hsi_to_lidar = nn.Conv2d(hsi_channels, lidar_channels, kernel_size=1, bias=False)
        self.hsi_gate = nn.Conv2d(hsi_channels * 2, hsi_channels, kernel_size=1)
        self.lidar_gate = nn.Conv2d(lidar_channels * 2, lidar_channels, kernel_size=1)

    def forward(self, hsi, lidar):
        lidar_projected = self.lidar_to_hsi(lidar)
        hsi_projected = self.hsi_to_lidar(hsi)
        hsi_gate = torch.sigmoid(self.hsi_gate(torch.cat([hsi, lidar_projected], dim=1)))
        lidar_gate = torch.sigmoid(self.lidar_gate(torch.cat([lidar, hsi_projected], dim=1)))
        return hsi + hsi_gate * lidar_projected, lidar + lidar_gate * hsi_projected


class ReceptiveQKVAttention(nn.Module):
    """Bidirectional cross-modal QKV attention with multi-receptive tokens.

    Three depthwise spatial branches (dilation 1, 2, and 4) enrich each token
    before HSI queries attend to LiDAR key/values and vice versa.
    """
    def __init__(self, hsi_channels, lidar_channels, num_heads=4):
        super().__init__()
        if hsi_channels != lidar_channels:
            raise ValueError('ReceptiveQKVAttention requires equal stream widths')
        if hsi_channels % num_heads != 0:
            raise ValueError('embedding width must be divisible by num_heads')
        self.receptive_hsi = nn.ModuleList([
            nn.Conv2d(hsi_channels, hsi_channels, 3, padding=rate, dilation=rate,
                      groups=hsi_channels, bias=False)
            for rate in (1, 2, 4)
        ])
        self.receptive_lidar = nn.ModuleList([
            nn.Conv2d(lidar_channels, lidar_channels, 3, padding=rate, dilation=rate,
                      groups=lidar_channels, bias=False)
            for rate in (1, 2, 4)
        ])
        self.hsi_to_lidar = nn.MultiheadAttention(hsi_channels, num_heads, batch_first=True)
        self.lidar_to_hsi = nn.MultiheadAttention(hsi_channels, num_heads, batch_first=True)
        self.hsi_norm = nn.LayerNorm(hsi_channels)
        self.lidar_norm = nn.LayerNorm(hsi_channels)

    @staticmethod
    def _tokens(x):
        return x.flatten(2).transpose(1, 2)

    @staticmethod
    def _map(tokens, height, width):
        return tokens.transpose(1, 2).reshape(tokens.size(0), tokens.size(2), height, width)

    @staticmethod
    def _receptive(x, branches):
        return x + sum(branch(x) for branch in branches) / len(branches)

    def forward(self, hsi, lidar):
        height, width = hsi.shape[-2:]
        hsi_tokens = self._tokens(self._receptive(hsi, self.receptive_hsi))
        lidar_tokens = self._tokens(self._receptive(lidar, self.receptive_lidar))
        hsi_context, _ = self.hsi_to_lidar(hsi_tokens, lidar_tokens, lidar_tokens, need_weights=False)
        lidar_context, _ = self.lidar_to_hsi(lidar_tokens, hsi_tokens, hsi_tokens, need_weights=False)
        hsi_out = self.hsi_norm(hsi_tokens + hsi_context)
        lidar_out = self.lidar_norm(lidar_tokens + lidar_context)
        return self._map(hsi_out, height, width), self._map(lidar_out, height, width)


class SelectiveDualConvolutionBlock(nn.Module):
    """Learned mixture of local and dilated spatial responses."""
    def __init__(self, channels):
        super().__init__()
        self.local = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.dilated = nn.Conv2d(channels, channels, kernel_size=3, padding=2, dilation=2, bias=False)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.norm = nn.BatchNorm2d(channels)
        self.activation = nn.ReLU(inplace=True)

    def forward(self, x):
        gate = self.gate(x)
        mixed = gate * self.local(x) + (1.0 - gate) * self.dilated(x)
        return self.activation(self.norm(x + mixed))


class ChannelRecalibration(nn.Module):
    """Lightweight squeeze-excitation recalibration for a modality stream."""
    def __init__(self, channels, reduction=8):
        super().__init__()
        hidden = max(1, channels // reduction)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, hidden, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden, channels, kernel_size=1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return x * self.gate(x)


class EdgeContourEnhancedAttention(nn.Module):
    """Input-derived contour gate that does not require edge annotations."""
    def __init__(self, channels):
        super().__init__()
        self.modulator = nn.Sequential(
            nn.Conv2d(channels + 1, channels, kernel_size=1),
            nn.BatchNorm2d(channels),
            nn.Sigmoid(),
        )

    @staticmethod
    def _edge_strength(x):
        dx = x[:, :, :, 1:] - x[:, :, :, :-1]
        dy = x[:, :, 1:, :] - x[:, :, :-1, :]
        dx = F.pad(dx.abs().mean(dim=1, keepdim=True), (0, 1, 0, 0))
        dy = F.pad(dy.abs().mean(dim=1, keepdim=True), (0, 0, 0, 1))
        return dx + dy

    def forward(self, x):
        edge = self._edge_strength(x)
        return x * self.modulator(torch.cat([x, edge], dim=1))

class S2ENet(nn.Module):

    def __init__(self, input_channels, input_channels2, n_classes, patch_size, dropout_rate=0.0,
                 use_acrs=False, use_rqkv=False, use_sdc=False, use_ecea=False):
        super(S2ENet, self).__init__()

        self.activation = nn.ReLU(inplace=True)
        self.avg_pool = nn.AdaptiveAvgPool2d((1, 1))
        self.planes_a = [128, 64, 32]
        self.planes_b = [8, 16, 32]
        self.dropout_rate = dropout_rate
        self.use_acrs = use_acrs
        self.use_rqkv = use_rqkv
        self.use_sdc = use_sdc
        self.use_ecea = use_ecea
        self.dropout = nn.Dropout(dropout_rate) if dropout_rate > 0 else nn.Identity()

        # For image a (7x7xinput_channels) --> (7x7xplanes_a[0])
        self.conv1_a = conv_bn_relu(input_channels, self.planes_a[0], kernel_size=3, padding=1, bias=True)
        # For image b (7x7xinput_channels2) --> (7x7xplanes_b[0])
        self.conv1_b = conv_bn_relu(input_channels2, self.planes_b[0], kernel_size=3, padding=1, bias=True)
        self.sdc_hsi = SelectiveDualConvolutionBlock(self.planes_a[0])
        self.sdc_lidar = SelectiveDualConvolutionBlock(self.planes_b[0])
        self.recalibrate_hsi = ChannelRecalibration(self.planes_a[0])
        self.recalibrate_lidar = ChannelRecalibration(self.planes_b[0])
        self.ecea_hsi = EdgeContourEnhancedAttention(self.planes_a[0])
        self.ecea_lidar = EdgeContourEnhancedAttention(self.planes_b[0])

        # For image a (7x7xplanes_a[0]) --> (7x7xplanes_a[1])
        self.conv2_a = conv_bn_relu(self.planes_a[0], self.planes_a[1], kernel_size=3, padding=1, bias=True)
        # For image b (7x7xplanes_b[0]) --> (7x7xplanes_b[1])
        self.conv2_b = conv_bn_relu(self.planes_b[0], self.planes_b[1], kernel_size=3, padding=1, bias=True)

        # For image a (7x7xplanes_a[1]) --> (7x7xplanes_a[2])
        self.conv3_a = conv_bn_relu(self.planes_a[1], self.planes_a[2], kernel_size=3, padding=1, bias=True)
        # For image b (7x7xplanes_b[1]) --> (7x7xplanes_b[2])
        self.conv3_b = conv_bn_relu(self.planes_b[1], self.planes_b[2], kernel_size=3, padding=1, bias=True)

        self.acrs_blocks = nn.ModuleList([
            AdaptiveCrossModalResidualSkip(hsi_channels, lidar_channels)
            for hsi_channels, lidar_channels in zip(self.planes_a, self.planes_b)
        ])
        self.rqkv = ReceptiveQKVAttention(self.planes_a[2], self.planes_b[2])

        self.SAEM = Spatial_Enhance_Module(in_channels=self.planes_a[2], inter_channels=self.planes_a[2]//2, size=patch_size)
        self.SEEM = Spectral_Enhance_Module(in_channels=self.planes_b[2], in_channels2=self.planes_a[2])

        self.FusionLayer = nn.Sequential(
            nn.Conv2d(
                in_channels=self.planes_a[2] * 2,
                out_channels=self.planes_a[2],
                kernel_size=1,
            ),
            nn.BatchNorm2d(self.planes_a[2]),
            nn.ReLU(),
        )
        self.fc = nn.Linear(self.planes_a[2], n_classes)

        # These projections expose comparable HSI and LiDAR representations at
        # every hierarchy level.  They are intentionally separate: agreement
        # is encouraged by MPSC during training, rather than hard-wiring the
        # two modalities to share a representation.
        prototype_dim = self.planes_a[2]
        self.hsi_prototype_projections = nn.ModuleList([
            nn.Conv2d(channels, prototype_dim, kernel_size=1)
            for channels in self.planes_a
        ])
        self.lidar_prototype_projections = nn.ModuleList([
            nn.Conv2d(channels, prototype_dim, kernel_size=1)
            for channels in self.planes_b
        ])

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x1, x2, return_features=False, return_embedding=False):
        x1 = self.conv1_a(x1)
        x2 = self.conv1_b(x2)
        if self.use_sdc:
            x1 = self.recalibrate_hsi(self.sdc_hsi(x1))
            x2 = self.recalibrate_lidar(self.sdc_lidar(x2))
        if self.use_ecea:
            x1 = self.ecea_hsi(x1)
            x2 = self.ecea_lidar(x2)
        if self.use_acrs:
            x1, x2 = self.acrs_blocks[0](x1, x2)
        if return_features:
            hsi_features = [self.hsi_prototype_projections[0](x1)]
            lidar_features = [self.lidar_prototype_projections[0](x2)]

        x1 = self.conv2_a(x1)
        x2 = self.conv2_b(x2)
        if self.use_acrs:
            x1, x2 = self.acrs_blocks[1](x1, x2)
        if return_features:
            hsi_features.append(self.hsi_prototype_projections[1](x1))
            lidar_features.append(self.lidar_prototype_projections[1](x2))

        x1 = self.conv3_a(x1)
        x2 = self.conv3_b(x2)
        if self.use_acrs:
            x1, x2 = self.acrs_blocks[2](x1, x2)
        if self.use_rqkv:
            x1, x2 = self.rqkv(x1, x2)
        if return_features:
            hsi_features.append(self.hsi_prototype_projections[2](x1))
            lidar_features.append(self.lidar_prototype_projections[2](x2))

        ss_x1 = self.SAEM(x1, x2)
        ss_x2 = self.SEEM(x2, x1)

        x = self.FusionLayer(torch.cat([ss_x1, ss_x2], 1))
        x = self.avg_pool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        logits = self.fc(x)

        if not return_features and not return_embedding:
            return logits

        if return_embedding and not return_features:
            return logits, x

        payload = {
            'hsi_levels': hsi_features,
            'lidar_levels': lidar_features,
        }
        if return_embedding:
            payload['embedding'] = x
        return logits, payload

# model = S2ENet(input_channels=64, input_channels2=2, n_classes=11, patch_size=7).cuda()
# input1 = torch.randn(64, 64, 7, 7).cuda()
# input2 = torch.randn(64, 2,  7, 7).cuda()
# flops, params = profile(model, inputs=(input1, input2))
# print('FLOPs = ' + str(flops/1000**3) + 'G')
# print('Params = ' + str(params/1000**2) + 'M')
# print(torchsummary.summary(model, [(64, 7, 7), (2, 7, 7)], batch_size=64, device='cuda'))

# img1 = torch.randn(16, 144, 7, 7)
# img2 = torch.randn(16, 1, 7, 7)
#
# net = S2ENet(input_channels=144, input_channels2=1, n_classes=15, patch_size=7)
#
# print(net(img1, img2).shape)
