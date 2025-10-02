from models import generator_monet, generator_real
import albumentations as A
from albumentations.pytorch import ToTensorV2
from PIL import Image
from typing import Tuple
import torch
import numpy as np
import cv2
import os
import time


class Style:
    def __init__(self, img: str, device: str, mode: str, reals_generated: str, monet_generated: str) -> None:
        self.img = img
        self.device = device
        self.mode = mode

        self.reals_generated = reals_generated
        self.monet_generated = monet_generated

        self.generator_monet = generator_monet.to(self.device)
        self.generator_real = generator_real.to(self.device)

        self.transform = A.Compose([
            A.Resize(width=128, height=128),
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255),
            ToTensorV2()])

    def preprocess_img(self) -> Tuple[torch.Tensor, int, int, str]:
        img = Image.open(self.img).convert('RGB')
        w, h = img.size
        transformed = self.transform(image=np.array(img))
        transformed_img = transformed["image"].to(self.device)
        name = os.path.basename(self.img)
        return transformed_img, w, h, name

    def prediction(self, img, w, h) -> np.ndarray:
        pred = None
        total_time = None
        if self.mode == "monet-to-real":
            start_time = time.time()
            pred = self.generator_real.predict(img)
            finish_time = time.time()
            total_time = finish_time - start_time

        elif self.mode == "real-to-monet":
            start_time = time.time()
            pred = self.generator_monet.predict(img)
            finish_time = time.time()
            total_time = finish_time - start_time

        print(f"Done! Took: {total_time:.4f} seconds")
        pred = cv2.resize(pred, (w, h))
        return pred

    def save(self, img, mode, name) -> None:
        if mode == "real-to-monet":
            path = os.path.join(self.monet_generated, f"generated_{name}")
            cv2.imwrite(path, img)
        elif mode == "monet-to-real":
            path = os.path.join(self.reals_generated, f"generated_{name}")
            cv2.imwrite(path, img)

    def __call__(self) -> None:
        img, w, h, name = self.preprocess_img()
        pred = self.prediction(img, w, h)
        self.save(pred, self.mode, name)



link = "reals_original/2.jpg"
device = "mps" if torch.backends.mps.is_available() else "cpu"
mode = "real_to_monet"
reals_generated = "reals_generated"
monet_generated = "monet_generated"
# style = Style(link, device, mode, reals_generated, monet_generated)
# style()
