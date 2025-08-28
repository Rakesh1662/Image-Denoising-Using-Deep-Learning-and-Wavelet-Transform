import os
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from PIL import Image
import numpy as np
from models.mwdcnn_v2 import MWDCNNv2
from utils.metrics import psnr, ssim

class DenoisingDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, img_size=(128, 128)):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.img_size = img_size
        self.noisy_imgs = [f for f in os.listdir(noisy_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        self.clean_imgs = [f for f in os.listdir(clean_dir) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
        # Build a mapping from clean name (without noise type) to clean file
        self.clean_map = {os.path.splitext(f)[0]: f for f in self.clean_imgs}

    def __len__(self):
        return len(self.noisy_imgs)

    def __getitem__(self, idx):
        noisy_img_name = self.noisy_imgs[idx]
        # Example: foo_aug0_gaussian.png -> foo_aug0.png
        base = noisy_img_name.split('_')[:-1]
        if len(base) > 1:
            clean_base = '_'.join(base)
        else:
            clean_base = base[0]
        clean_img_name = clean_base + '.png'
        # Fallback: if not found, try removing extension and matching
        clean_img_file = self.clean_map.get(os.path.splitext(clean_img_name)[0], None)
        if clean_img_file is None:
            raise FileNotFoundError(f"No matching clean image for {noisy_img_name}")
        noisy_img = Image.open(os.path.join(self.noisy_dir, noisy_img_name)).convert('RGB').resize(self.img_size, Image.LANCZOS)
        clean_img = Image.open(os.path.join(self.clean_dir, clean_img_file)).convert('RGB').resize(self.img_size, Image.LANCZOS)
        noisy_img = np.array(noisy_img).astype(np.float32) / 255.0
        clean_img = np.array(clean_img).astype(np.float32) / 255.0
        noisy_img = torch.from_numpy(noisy_img.transpose(2, 0, 1))
        clean_img = torch.from_numpy(clean_img.transpose(2, 0, 1))
        return noisy_img, clean_img

def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--noisy_dir', type=str, default='data/noisy')
    parser.add_argument('--clean_dir', type=str, default='data/clean')
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--weights', type=str, default='mwdcnn_v2_denoise.pth')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    dataset = DenoisingDataset(args.noisy_dir, args.clean_dir)
    dataloader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)

    def get_model(device):
        model = MWDCNNv2().to(device)
        return model

    model = get_model(device)
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.eval()

    total_psnr, total_ssim = 0, 0
    with torch.no_grad():
        for noisy, clean in dataloader:
            noisy, clean = noisy.to(device), clean.to(device)
            output = model(noisy)
            output_np = output.squeeze().permute(1,2,0).detach().cpu().numpy()
            clean_np = clean.squeeze().permute(1,2,0).cpu().numpy()
            total_psnr += psnr(output_np, clean_np)
            total_ssim += ssim(output_np, clean_np)
    avg_psnr = total_psnr / len(dataset)
    avg_ssim = total_ssim / len(dataset)
    print(f'Test PSNR: {avg_psnr:.2f}, SSIM: {avg_ssim:.4f}')

if __name__ == '__main__':
    main()
