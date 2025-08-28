import torch
import torch.nn as nn
from pytorch_wavelets import DWTForward, DWTInverse

class ResidualDenseBlock(nn.Module):
    def __init__(self, in_channels, growth_channels=32, num_layers=4):
        super().__init__()
        self.layers = nn.ModuleList()
        channels = in_channels
        for i in range(num_layers):
            self.layers.append(nn.Conv2d(channels, growth_channels, 3, padding=1))
            channels += growth_channels
        self.lrelu = nn.ReLU(inplace=True)
        self.local_feature_fusion = nn.Conv2d(channels, in_channels, 1)
    def forward(self, x):
        features = [x]
        for conv in self.layers:
            out = conv(torch.cat(features, 1))
            out = self.lrelu(out)
            features.append(out)
        out = torch.cat(features, 1)
        out = self.local_feature_fusion(out)
        return out + x

class DynamicConv2d(nn.Module):
    """
    Dynamic convolution: generates weights dynamically given the input (simplified version).
    """
    def __init__(self, in_channels, out_channels, kernel_size=3, reduction=4):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.padding = kernel_size // 2
        # Weight generator (WG): global pooling + FC layers
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        hidden_channels = max(in_channels // reduction, 1)
        self.fc1 = nn.Conv2d(in_channels, hidden_channels, 1)
        self.relu = nn.ReLU(inplace=True)
        self.fc2 = nn.Conv2d(hidden_channels, out_channels * in_channels * kernel_size * kernel_size, 1)
    def forward(self, x):
        B, C, H, W = x.size()
        w = self.global_pool(x)
        w = self.relu(self.fc1(w))
        w = self.fc2(w) # [B, out*in*k*k, 1, 1]
        w = w.view(B, self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)
        # Apply dynamic conv for each sample in batch
        outs = []
        for i in range(B):
            out = nn.functional.conv2d(x[i:i+1], w[i], padding=self.padding)
            outs.append(out)
        return torch.cat(outs, dim=0)

class DynamicConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.dynamic_conv = DynamicConv2d(in_channels, out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(out_channels, out_channels, 3, padding=1)
    def forward(self, x):
        out = self.dynamic_conv(x)
        out = self.relu(out)
        out = self.conv(out)
        return out

class WaveletEnhancementBlock(nn.Module):
    def __init__(self, in_channels, rdb_channels=64, rdb_layers=4, num_rdb=3, wave='haar'):
        super().__init__()
        self.dwt = DWTForward(J=1, wave=wave, mode='zero')
        self.idwt = DWTInverse(wave=wave, mode='zero')
        self.rdbs = nn.ModuleList([
            ResidualDenseBlock(in_channels * 4, rdb_channels, rdb_layers) for _ in range(num_rdb)
        ])
        self.conv = nn.Conv2d(in_channels * 4, in_channels * 4, 3, padding=1)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        yl, yh = self.dwt(x)  # yl: [B, C, H/2, W/2], yh: [(B, C, 3, H/2, W/2)]
        yh = yh[0]  # [B, C, 3, H/2, W/2]
        ll = yl
        lh = yh[:, :, 0, :, :]
        hl = yh[:, :, 1, :, :]
        hh = yh[:, :, 2, :, :]
        subbands = torch.cat([ll, lh, hl, hh], dim=1)  # [B, 4C, H/2, W/2]
        out = subbands
        for rdb in self.rdbs:
            out = rdb(out)
        out = self.relu(self.conv(out))
        C = x.shape[1]
        ll_dn, lh_dn, hl_dn, hh_dn = torch.split(out, C, dim=1)
        yh_dn = torch.stack([lh_dn, hl_dn, hh_dn], dim=2)
        out = self.idwt((ll_dn, [yh_dn]))
        return out

class MWDCNNv2(nn.Module):
    def __init__(self, in_channels=3, features=64, wave='haar'):
        super().__init__()
        self.dcb = DynamicConvBlock(in_channels, features)
        self.web = WaveletEnhancementBlock(features, rdb_channels=features, rdb_layers=4, num_rdb=3, wave=wave)
        self.rdb = ResidualDenseBlock(features, growth_channels=features, num_layers=4)
        self.conv_out = nn.Conv2d(features, in_channels, 3, padding=1)
    def forward(self, x):
        x1 = self.dcb(x)
        x2 = self.web(x1)
        x3 = self.rdb(x2)
        out = self.conv_out(x3)
        out = torch.clamp(out + x, 0., 1.)  # Global residual connection
        return out
