import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
import numpy as np
from PIL import Image
from tqdm import tqdm
from models.mwdcnn_v2 import MWDCNNv2
from utils.metrics import psnr, ssim

# Simple dataset for noisy-clean image pairs
def default_loader(path):
    return Image.open(path).convert('RGB')

class ImagePairDataset(Dataset):
    def __init__(self, noisy_dir, clean_dir, transform=None, loader=default_loader):
        self.noisy_dir = noisy_dir
        self.clean_dir = clean_dir
        self.noisy_imgs = sorted(os.listdir(noisy_dir))
        self.clean_imgs = sorted(os.listdir(clean_dir))
        self.transform = transform
        self.loader = loader
    def __len__(self):
        return len(self.noisy_imgs)
    def __getitem__(self, idx):
        noisy_img = self.loader(os.path.join(self.noisy_dir, self.noisy_imgs[idx]))
        clean_img = self.loader(os.path.join(self.clean_dir, self.clean_imgs[idx]))
        if self.transform:
            noisy_img = self.transform(noisy_img)
            clean_img = self.transform(clean_img)
        return noisy_img, clean_img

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
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--save_path', type=str, default='mwdcnn_v2_denoise.pth')
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    transform = transforms.Compose([
        transforms.ToTensor(),
    ])

    dataset = DenoisingDataset(args.noisy_dir, args.clean_dir)
    dataloader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True, num_workers=2)

    model = MWDCNNv2().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.MSELoss()

    best_psnr = 0
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        for noisy, clean in tqdm(dataloader, desc=f'Epoch {epoch+1}/{args.epochs}'):
            try:
                noisy, clean = noisy.to(device).float(), clean.to(device).float()
                optimizer.zero_grad()
                output = model(noisy)
                loss = criterion(output, clean)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
            except Exception as e:
                print(f"Error in batch: {e}")
                print(f"noisy shape: {noisy.shape}, dtype: {noisy.dtype}, device: {noisy.device}")
                print(f"clean shape: {clean.shape}, dtype: {clean.dtype}, device: {clean.device}")
                raise
        print(f'Epoch {epoch+1}, Loss: {epoch_loss/len(dataloader):.6f}')
        # Validation: compute PSNR on a few samples
        model.eval()
        with torch.no_grad():
            val_psnr = 0
            for i in range(4):
                noisy, clean = dataset[i]
                noisy, clean = noisy.unsqueeze(0).to(device).float(), clean.unsqueeze(0).to(device).float()
                output = model(noisy)
                print(f"output.requires_grad: {output.requires_grad}, clean.requires_grad: {clean.requires_grad}")
                output_np = output.squeeze().permute(1,2,0).detach().cpu().numpy()
                clean_np = clean.squeeze().permute(1,2,0).cpu().numpy()
                val_psnr += psnr(output_np, clean_np)
            val_psnr /= 4
            print(f'Validation PSNR: {val_psnr:.2f}')
            if val_psnr > best_psnr:
                best_psnr = val_psnr
                torch.save(model.state_dict(), args.save_path)
                print(f'Model saved to {args.save_path}')

if __name__ == '__main__':
    main()
