import os
import shutil
from datetime import datetime
from PIL import Image
import numpy as np
from skimage.util import random_noise

# --- PARAMETERS ---
CLEAN_DIR = 'data/clean'
AUG_COUNT = 3
IMG_SIZE = (128, 128)
NOISE_TYPES = [
    ('gaussian', {'var': 0.01}),
    ('s&p', {'amount': 0.05}),
    ('speckle', {'var': 0.01}),
    ('poisson', {})
]

# --- FIND OR CREATE OUTPUT DIRS ---
base_aug_dir = 'data/augmented'
os.makedirs(base_aug_dir, exist_ok=True)

# Find latest aggregated folder
existing = [d for d in os.listdir(base_aug_dir) if os.path.isdir(os.path.join(base_aug_dir, d))]
if existing:
    latest = max(existing, key=lambda x: os.path.getmtime(os.path.join(base_aug_dir, x)))
    base_out_dir = os.path.join(base_aug_dir, latest)
else:
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    base_out_dir = os.path.join(base_aug_dir, timestamp)
    os.makedirs(base_out_dir)

CLEAN_AUG_DIR = os.path.join(base_out_dir, 'clean')
NOISY_AUG_DIR = os.path.join(base_out_dir, 'noisy')
os.makedirs(CLEAN_AUG_DIR, exist_ok=True)
os.makedirs(NOISY_AUG_DIR, exist_ok=True)

# --- AUGMENTATION AND NOISE ---
def augment_and_noise(img):
    # Random flip
    if np.random.rand() > 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    # Random rotation
    angle = np.random.choice([0, 90, 180, 270])
    img = img.rotate(angle)
    return img

def add_noise(img_arr, noise_type, params):
    return random_noise(img_arr, mode=noise_type, **params)

# --- PROCESS ALL IMAGES ---
for fname in os.listdir(CLEAN_DIR):
    if not fname.lower().endswith(('.png', '.jpg', '.jpeg')):
        continue
    img_path = os.path.join(CLEAN_DIR, fname)
    img = Image.open(img_path).convert('RGB').resize(IMG_SIZE, Image.LANCZOS)
    for i in range(AUG_COUNT):
        aug_img = augment_and_noise(img)
        aug_img_arr = np.array(aug_img) / 255.0
        for noise_type, params in NOISE_TYPES:
            noisy_arr = add_noise(aug_img_arr, noise_type, params)
            # Save clean aug (only once per aug)
            clean_aug_name = f'{os.path.splitext(fname)[0]}_aug{i}.png'
            clean_aug_path = os.path.join(CLEAN_AUG_DIR, clean_aug_name)
            if not os.path.exists(clean_aug_path):
                aug_img.save(clean_aug_path)
            # Save noisy aug
            noisy_name = f'{os.path.splitext(fname)[0]}_aug{i}_{noise_type}.png'
            noisy_img = Image.fromarray((np.clip(noisy_arr, 0, 1) * 255).astype(np.uint8))
            noisy_img.save(os.path.join(NOISY_AUG_DIR, noisy_name))

print(f'Augmented and noisy images with multiple noise types saved in: {base_out_dir}')
