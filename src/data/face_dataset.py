"""Feeds face crops to the neural networks."""
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.config import PROCESSED
from src.data.transforms import build_transform


class FaceDataset(Dataset):
    def __init__(self, frame, augment):
        self.files, self.labels = frame.file.tolist(), frame.label.astype("float32").tolist()
        self.transform = build_transform(augment)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        with Image.open(PROCESSED / "faces" / self.files[i]) as image:
            return self.transform(image.convert("RGB")), self.labels[i]


def make_loader(frame, config, training):
    return DataLoader(FaceDataset(frame, training and config["augment"]),
                      batch_size=config["batch_size"] * (1 if training else 2), shuffle=training,
                      drop_last=training, num_workers=config["workers"], pin_memory=True,
                      persistent_workers=training)
