import pywt
import torch
import torch.nn.functional as F

# 2D Discrete Wavelet Transform for a batch of images (PyTorch tensors)
def dwt2d(x, wave='haar'):
    # x: [B, C, H, W]
    B, C, H, W = x.shape
    coeffs = []
    for b in range(B):
        cfs = []
        for c in range(C):
            ll, (lh, hl, hh) = pywt.dwt2(x[b, c].detach().cpu().numpy(), wave)
            # All outputs are numpy arrays, convert to torch tensors (no grad)
            cfs.append([
                torch.tensor(ll, dtype=torch.float32),
                torch.tensor(lh, dtype=torch.float32),
                torch.tensor(hl, dtype=torch.float32),
                torch.tensor(hh, dtype=torch.float32)
            ])
        coeffs.append(cfs)
    ll = torch.stack([torch.stack([coeffs[b][c][0] for c in range(C)]) for b in range(B)])
    lh = torch.stack([torch.stack([coeffs[b][c][1] for c in range(C)]) for b in range(B)])
    hl = torch.stack([torch.stack([coeffs[b][c][2] for c in range(C)]) for b in range(B)])
    hh = torch.stack([torch.stack([coeffs[b][c][3] for c in range(C)]) for b in range(B)])
    return ll, lh, hl, hh

def idwt2d(ll, lh, hl, hh, wave='haar'):
    # ll, lh, hl, hh: [B, C, H//2, W//2]
    B, C, H, W = ll.shape
    imgs = []
    for b in range(B):
        img_c = []
        for c in range(C):
            rec = pywt.idwt2((ll[b, c].detach().cpu().numpy(), (lh[b, c].detach().cpu().numpy(), hl[b, c].detach().cpu().numpy(), hh[b, c].detach().cpu().numpy())), wave)
            img_c.append(torch.tensor(rec, dtype=torch.float32))
        imgs.append(torch.stack(img_c))
    imgs = torch.stack(imgs)
    return imgs
