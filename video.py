import albumentations as A
import torch.backends.mps
from albumentations.pytorch import ToTensorV2
import numpy as np
import cv2
import os
import time
from models import generator_monet


from tqdm import tqdm
from video_dataset import VideoDataset
from torch.utils.data import DataLoader

class VideoStyle:
    def __init__(self, path, base_dir, dir_to_save, device):

        self.path = path
        self.base_dir = base_dir
        self.dir_to_save = dir_to_save
        self.frames = []
        self.device = device
        self.model = generator_monet.to(self.device)

        self.transform = A.Compose([
            A.Resize(width=256, height=256),
            A.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5], max_pixel_value=255),
            ToTensorV2()])

    def handle_frame(self, frame):
        transformed = self.transform(image=np.array(frame))
        upd_img = transformed["image"].to(self.device)
        return upd_img

    def __call__(self):
        # path = os.path.join(self.base_dir, self.name)
        cap = cv2.VideoCapture(self.path)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25.0

        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        name = os.path.basename(self.path)

        output_path = os.path.join(self.dir_to_save, f"upd_{name}")

        out = cv2.VideoWriter(output_path, fourcc, fps, (512, 512), isColor=True)

        print("Loading...")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            upd_frame = self.handle_frame(frame)

            self.frames.append(upd_frame)

        cap.release()

        video = VideoDataset(self.frames)
        video_dl = DataLoader(video, batch_size=1)

        start = time.time()
        for batch in tqdm(video_dl):
            batch = batch.to(self.device)

            res = self.model.predict(batch)

            processed_frame = cv2.resize(res, (512, 512))
            processed_frame = cv2.cvtColor(processed_frame, cv2.COLOR_RGB2BGR)

            out.write(processed_frame)

        finish = time.time()
        print(f"Done! Process took: {finish - start:.2f}s")
        out.release()

path = "/Users/maxkucher/cycle_gan/videos/video_1.mov"
base_dir = "videos"
dir_to_save = "videos_generated"
device = "mps" if torch.backends.mps.is_available() else "cpu"
# video = VideoStyle(path, base_dir, dir_to_save, device)
# video()



