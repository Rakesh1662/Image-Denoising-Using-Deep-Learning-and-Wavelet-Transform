# Image Denoising with Hybrid Wavelet-CNN (MWDCNNv2)

## Project Overview
This project implements a state-of-the-art image denoising pipeline using a hybrid neural network architecture that combines discrete wavelet transforms (DWT/IDWT) with deep convolutional neural networks (CNNs). The model, MWDCNNv2, is designed for robustness against multiple noise types and achieves high denoising performance on real and synthetic images.

---

## Folder Structure
```
image_denoising_wavelet/
├── train.py                  # Training script
├── test.py                   # Testing script
├── denoise_gui.py            # PyQt5 GUI for real-time denoising
├── augment_and_noise.py      # Script for data augmentation and multi-noise generation
├── models/
│   └── mwdcnn_v2.py          # MWDCNNv2 model definition
├── utils/
│   ├── metrics.py            # PSNR/SSIM and other metrics
│   └── wavelet.py            # DWT/IDWT and wavelet utilities
├── data/
│   ├── clean/                # Original clean images
│   ├── clean_aug/            # Augmented clean images (if used)
│   ├── clean_test/           # Clean test images
│   ├── noisy/                # Original noisy images (if used)
│   ├── noisy_aug/            # Augmented noisy images (if used)
│   ├── noisy_test/           # Noisy test images
│   └── augmented/            # Aggregated, timestamped folders for new data
├── mwdcnn_v2_denoise_multi_noise.pth # Trained model weights
├── requirements.txt          # Python dependencies
├── README.md                 # Quick start and summary
└── PROJECT_DOCUMENTATION.md  # This file (full documentation)
```

---

## Model: MWDCNNv2
- **Hybrid design:** Combines DWT/IDWT with CNN blocks.
- **Dynamic Convolutional Block (DCB):** Learns adaptive filters for each input.
- **Residual Dense Blocks (RDB):** Deep, densely-connected conv layers for rich feature extraction.
- **Wavelet Enhancement Block (WEB):** Processes wavelet subbands and reconstructs via IDWT.
- **Global Residual Connection:** Improves stability and denoising.
- **End-to-end trainable** and robust to multiple noise types.

---

## Data Preparation & Augmentation
- Use `augment_and_noise.py` to generate new training data with multiple noise types (Gaussian, salt & pepper, speckle, Poisson).
- Augmented images are saved in the latest folder under `data/augmented/`, with subfolders `clean/` and `noisy/`.
- Each noisy image is paired with its corresponding clean image for training/testing.

---

## Training
Run:
```
python train.py --noisy_dir data/augmented/<latest>/noisy --clean_dir data/augmented/<latest>/clean --epochs 50 --device cuda --save_path mwdcnn_v2_denoise_multi_noise.pth
```
- Replace `<latest>` with the latest timestamped folder in `data/augmented/`.
- Model weights are saved as `mwdcnn_v2_denoise_multi_noise.pth`.

---

## Testing
Run:
```
python test.py --noisy_dir data/augmented/<latest>/noisy --clean_dir data/augmented/<latest>/clean --device cuda --weights mwdcnn_v2_denoise_multi_noise.pth
```
- Outputs PSNR and SSIM on the test set.

---

## GUI Inference
Run:
```
python denoise_gui.py
```
- Load any image, add noise, and denoise in real time with metrics.

---

## Results
- **Best model:** MWDCNNv2 trained on multi-noise data
- **Test PSNR:** ~35.76
- **Test SSIM:** ~0.9430
- Robust to multiple noise types and strong generalization.

---

## How to Extend
- Add more noise types or data via `augment_and_noise.py`.
- Tune model depth, width, or training epochs in `models/mwdcnn_v2.py` and `train.py`.
- Use the GUI for real-world testing and visualization.

---

## Requirements
- Python 3.8+
- torch, torchvision
- numpy, scikit-image, Pillow
- pytorch_wavelets
- PyQt5 (for GUI)

Install with:
```
pip install -r requirements.txt
```

---

## Credits
- MWDCNNv2 architecture inspired by recent research on wavelet+CNN hybrid denoising.
- Developed and organized for robust, practical image denoising workflows.

---

For further details, see code comments and the README.md for a quick start.
