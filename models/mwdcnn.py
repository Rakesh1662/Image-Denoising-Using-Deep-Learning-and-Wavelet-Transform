import torch
import torch.nn as nn
import torch.nn.functional as F
from utils.wavelet import dwt2d, idwt2d

# Dynamic Convolutional Block (DCB)
class DynamicConvLayer(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size//2)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        return self.relu(self.conv(x))

class DCB(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = DynamicConvLayer(in_channels, out_channels)
        self.cr = nn.Conv2d(out_channels, out_channels, 1)
    def forward(self, x):
        x = self.conv(x)
        x = self.cr(x)
        return x

# Residual Dense Block (RDB)
class RDB(nn.Module):
    def __init__(self, in_channels, growth_rate=32, num_layers=3):
        super().__init__()
        self.layers = nn.ModuleList()
        chs = in_channels
        for i in range(num_layers):
            self.layers.append(nn.Conv2d(chs, growth_rate, 3, padding=1))
            chs += growth_rate
        self.lff = nn.Conv2d(chs, in_channels, 1)
        self.relu = nn.ReLU(inplace=True)
    def forward(self, x):
        feats = [x]
        for layer in self.layers:
            out = self.relu(layer(torch.cat(feats, 1)))
            feats.append(out)
        out = torch.cat(feats, 1)
        out = self.lff(out)
        return out + x

# Wavelet Transform and Enhancement Block (WEB)
class WEB(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.fe = nn.Conv2d(in_channels, in_channels, 3, padding=1)
    def forward(self, x):
        return self.fe(x)

# MWDCNN Model
class MWDCNN(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, features=64):
        super().__init__()
        self.dcb = DCB(in_channels, features)
        self.web = WEB(features)
        self.rdb = RDB(features)
        self.conv_out = nn.Conv2d(features, out_channels, 3, padding=1)
    def forward(self, x):
        device = x.device
        # DCB
        x = self.dcb(x)
        # Wavelet decomposition
        ll, lh, hl, hh = dwt2d(x)
        ll, lh, hl, hh = ll.to(device), lh.to(device), hl.to(device), hh.to(device)
        # Enhance low-frequency with WEB
        ll = self.web(ll)
        # Denoise with RDB
        ll = self.rdb(ll)
        # Inverse wavelet
        out = idwt2d(ll, lh, hl, hh)
        out = out.to(device)
        out = self.conv_out(out)
        return out
