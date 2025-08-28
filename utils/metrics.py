import numpy as np
from skimage.metrics import peak_signal_noise_ratio as compare_psnr
from skimage.metrics import structural_similarity as compare_ssim

def psnr(img1, img2):
    # img1, img2: numpy arrays, [H, W, C] or [H, W]
    return compare_psnr(img1, img2, data_range=1.0)

def ssim(img1, img2):
    # img1, img2: numpy arrays, [H, W, C] or [H, W]
    if img1.ndim == 3:
        ssim_val = np.mean([compare_ssim(img1[..., i], img2[..., i], data_range=1.0) for i in range(img1.shape[-1])])
    else:
        ssim_val = compare_ssim(img1, img2, data_range=1.0)
    return ssim_val
