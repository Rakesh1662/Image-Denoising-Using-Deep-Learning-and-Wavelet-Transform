# Image Denoising with Hybrid Wavelet-CNN (MWDCNNv2)

## Quick Start Guide

This project provides a robust pipeline for denoising real-world images using a hybrid neural network that combines wavelet transforms with deep CNNs. The model (MWDCNNv2) is trained to handle multiple noise types and is easy to use for both research and practical applications.

---

## 1. Setup
- Install dependencies:
  ```bash
  pip install -r requirements.txt
  ```

---

## 2. Data Preparation
- Place your clean images in `data/clean/`.
- Generate augmented and noisy images with:
  ```bash
  python augment_and_noise.py
  ```
- New images will be saved in the latest folder under `data/augmented/clean/` and `data/augmented/noisy/`.

---

## 3. Training
- Train the model using the latest aggregated dataset:
  ```bash
  python train.py --noisy_dir data/augmented/<latest>/noisy --clean_dir data/augmented/<latest>/clean --epochs 50 --device cuda --save_path mwdcnn_v2_denoise_multi_noise.pth
  ```
  Replace `<latest>` with the latest timestamped folder in `data/augmented/`.

---

## 4. Testing
- Evaluate the trained model:
  ```bash
  python test.py --noisy_dir data/augmented/<latest>/noisy --clean_dir data/augmented/<latest>/clean --device cuda --weights mwdcnn_v2_denoise_multi_noise.pth
  ```

---

## 5. GUI Inference
- Run the PyQt5 GUI for real-time denoising and visualization:
  ```bash
  python denoise_gui.py
  ```
- Load any image, add noise, and see instant denoising results with metrics.

---

## Model Highlights
- **MWDCNNv2**: Hybrid of wavelet transforms and deep CNNs, robust to multiple noise types.
- **Best Results**: PSNR ~35.76, SSIM ~0.9430 on multi-noise data.

---

## Project Structure
- See `PROJECT_DOCUMENTATION.md` for full details on folders, model, and workflow.

---

## Example Workflow Diagram

```
[Clean Images] ---> [augment_and_noise.py] ---> [Augmented Clean/Noisy Images]
                                                    |
                                                    v
                                        [train.py / test.py]
                                                    |
                                                    v
                                         [MWDCNNv2 Model]
                                                    |
                                                    v
                                         [denoise_gui.py]
```

---

## Example: Denoising an Image via Script

```python
from PIL import Image
import torch
from torchvision import transforms
from models.mwdcnn_v2 import MWDCNNv2

# Load noisy image
img = Image.open('path/to/noisy_image.png').convert('RGB')
tensor = transforms.ToTensor()(img).unsqueeze(0).to('cuda')

# Load model
model = MWDCNNv2().to('cuda')
model.load_state_dict(torch.load('mwdcnn_v2_denoise_multi_noise.pth'))
model.eval()

# Denoise
with torch.no_grad():
    denoised = model(tensor)

den_img = denoised.squeeze().permute(1, 2, 0).cpu().numpy()
from PIL import Image
Image.fromarray((den_img.clip(0, 1) * 255).astype('uint8')).save('denoised_output.png')
```

---

## Credits
- MWDCNNv2 inspired by recent research on hybrid wavelet-CNN denoising.
- Developed for practical, high-quality image denoising.

---

For questions or further customization, see the code comments or documentation, or reach out to your AI assistant!
