import sys
import os
from PyQt5.QtWidgets import (
    QApplication, QWidget, QLabel, QPushButton, QFileDialog, QHBoxLayout, QVBoxLayout, QMessageBox, QComboBox
)
from PyQt5.QtGui import QPixmap, QImage
from PyQt5.QtCore import Qt
from PIL import Image
import numpy as np
import torch
from torchvision import transforms
from models.mwdcnn_v2 import MWDCNNv2
from utils.metrics import psnr, ssim
from skimage.util import random_noise

class DenoiseApp(QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle('Real-Time Image Denoising with MWDCNNv2 (PyQt5)')
        self.resize(1200, 400)
        self.model = None
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.initUI()
        self.clean_img = None
        self.noisy_img = None
        self.denoised_img = None

    def initUI(self):
        layout = QVBoxLayout()
        btn_layout = QHBoxLayout()

        self.noise_combo = QComboBox()
        self.noise_combo.addItems(['gaussian', 's&p', 'speckle', 'poisson','Dont add noise'])
        btn_layout.addWidget(QLabel('Noise Type:'))
        btn_layout.addWidget(self.noise_combo)

        self.load_btn = QPushButton('Load Real Image')
        self.load_btn.clicked.connect(self.load_image)
        btn_layout.addWidget(self.load_btn)

        self.save_noise_btn = QPushButton('Save Noised Image')
        self.save_noise_btn.clicked.connect(self.save_noisy_image)
        btn_layout.addWidget(self.save_noise_btn)
        #self.save_noise_btn.setEnabled(False)

        self.denoise_btn = QPushButton('Denoise')
        self.denoise_btn.clicked.connect(self.denoise_image)
        btn_layout.addWidget(self.denoise_btn)
        self.denoise_btn.setEnabled(False)

        self.save_btn = QPushButton('Save Denoised Image')
        self.save_btn.clicked.connect(self.save_image)
        btn_layout.addWidget(self.save_btn)
        self.save_btn.setEnabled(False)

        layout.addLayout(btn_layout)

        # Image display
        self.orig_label = QLabel('Original (Clean) Image')
        self.orig_label.setAlignment(Qt.AlignCenter)
        self.noisy_label = QLabel('Noisy Image')
        self.noisy_label.setAlignment(Qt.AlignCenter)
        self.denoised_label = QLabel('Denoised Image')
        self.denoised_label.setAlignment(Qt.AlignCenter)
        img_layout = QHBoxLayout()
        img_layout.addWidget(self.orig_label)
        img_layout.addWidget(self.noisy_label)
        img_layout.addWidget(self.denoised_label)
        layout.addLayout(img_layout)

        # Info label
        self.info_label = QLabel('')
        layout.addWidget(self.info_label)

        self.setLayout(layout)

    def load_image(self):
        fname, _ = QFileDialog.getOpenFileName(self, 'Open Real Image', '', 'Images (*.png *.jpg *.jpeg)')
        if fname:
            img = Image.open(fname).convert('RGB').resize((128, 128), Image.LANCZOS)
            self.clean_img = np.array(img) / 255.0
            # Show clean image
            clean_uint8 = (self.clean_img * 255).astype(np.uint8)
            pixmap_clean = QPixmap.fromImage(QImage(clean_uint8.tobytes(), 128, 128, 3 * 128, QImage.Format_RGB888)).scaled(400, 400, Qt.KeepAspectRatio)
            self.orig_label.setPixmap(pixmap_clean)
            # Add selected noise
            noise_type = self.noise_combo.currentText()
            if noise_type == 'gaussian':
                self.noisy_img = random_noise(self.clean_img, mode='gaussian', var=0.01)
            elif noise_type == 's&p':
                self.noisy_img = random_noise(self.clean_img, mode='s&p', amount=0.05)
            elif noise_type == 'speckle':
                self.noisy_img = random_noise(self.clean_img, mode='speckle', var=0.01)
            elif noise_type == 'poisson':
                self.noisy_img = random_noise(self.clean_img, mode='poisson')
            else:
                self.noisy_img = self.clean_img.copy()
            noisy_uint8 = (np.clip(self.noisy_img, 0, 1) * 255).astype(np.uint8)
            pixmap_noisy = QPixmap.fromImage(QImage(noisy_uint8.tobytes(), 128, 128, 3 * 128, QImage.Format_RGB888)).scaled(400, 400, Qt.KeepAspectRatio)
            self.noisy_label.setPixmap(pixmap_noisy)
            self.denoised_label.clear()
            self.info_label.setText('')
            self.denoise_btn.setEnabled(True)
            self.save_btn.setEnabled(False)

    def denoise_image(self):
        if self.noisy_img is None:
            QMessageBox.warning(self, 'Error', 'No noisy image loaded!')
            return
        # Load model if not already loaded
        if self.model is None:
            self.model = MWDCNNv2().to(self.device)
            self.model.load_state_dict(torch.load('mwdcnn_v2_denoise.pth', map_location=self.device))
            self.model.eval()
        tensor = transforms.ToTensor()(Image.fromarray((np.clip(self.noisy_img,0,1)*255).astype(np.uint8))).unsqueeze(0).to(self.device)
        with torch.no_grad():
            denoised = self.model(tensor)
        denoised_img = denoised.squeeze().permute(1, 2, 0).cpu().numpy()
        self.denoised_img = (np.clip(denoised_img, 0, 1) * 255).astype(np.uint8)
        pixmap_denoised = QPixmap.fromImage(QImage(self.denoised_img.tobytes(), 128, 128, 3 * 128, QImage.Format_RGB888)).scaled(400, 400, Qt.KeepAspectRatio)
        self.denoised_label.setPixmap(pixmap_denoised)
        self.save_btn.setEnabled(True)
        # Show PSNR/SSIM if clean is available
        if self.clean_img is not None:
            psnr_val = psnr(denoised_img, self.clean_img)
            ssim_val = ssim(denoised_img, self.clean_img)
            self.info_label.setText(f'PSNR: {psnr_val:.2f}, SSIM: {ssim_val:.4f}')
        else:
            self.info_label.setText('No clean image available for PSNR/SSIM.')

    def save_noisy_image(self):
        if self.noisy_img is None:
            QMessageBox.warning(self, 'Error', 'No noised image to save!')
            return
        fname, _ = QFileDialog.getSaveFileName(self, 'Save Noised Image', 'Noised_output.jpg', 'Images (*.png *.jpg *.jpeg)')
        if fname:
            noisy_uint8 = (np.clip(self.noisy_img, 0, 1) * 255).astype(np.uint8)
            Image.fromarray(noisy_uint8).save(fname)
            QMessageBox.information(self, 'Saved', f'Noised image saved as {fname}')

    def save_image(self):
        if self.denoised_img is None:
            QMessageBox.warning(self, 'Error', 'No denoised image to save!')
            return
        fname, _ = QFileDialog.getSaveFileName(self, 'Save Denoised Image', 'denoised_output.jpg', 'Images (*.png *.jpg *.jpeg)')
        if fname:
            Image.fromarray(self.denoised_img).save(fname)
            QMessageBox.information(self, 'Saved', f'Denoised image saved as {fname}')

if __name__ == '__main__':
    import matplotlib
    matplotlib.use('Agg')  # for safety in some environments
    app = QApplication([])
    window = DenoiseApp()
    window.show()
    app.exec_()
