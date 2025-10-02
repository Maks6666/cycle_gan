from torch.utils.data import Dataset

class VideoDataset(Dataset):
    def __init__(self, video_list):
        self.video_list = video_list
    def __len__(self):
        return len(self.video_list)
    def __getitem__(self, idx):
        img = self.video_list[idx]
        return img