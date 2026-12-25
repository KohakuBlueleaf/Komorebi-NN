"""CIFAR-10, for the examples that train on images."""

import tarfile
from pathlib import Path

import torch
from torch.utils.data import Dataset

URL = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
CLASSES = 10


class Cifar(Dataset):
    """CIFAR-10's images in [-1, 1] and their labels, downloaded once into `folder`;
    those for training are flipped at random."""

    def __init__(self, folder, train):
        self.train = train
        files = Path(folder) / "cifar-10-batches-bin"
        if not files.exists():
            files.parent.mkdir(parents=True, exist_ok=True)
            packed = files.parent / "cifar-10-binary.tar.gz"
            torch.hub.download_url_to_file(URL, str(packed))
            with tarfile.open(packed) as tar:
                tar.extractall(files.parent, filter="data")
        names = (
            [f"data_batch_{n}.bin" for n in range(1, 6)]
            if train
            else ["test_batch.bin"]
        )
        rows = bytearray(b"".join((files / name).read_bytes() for name in names))
        rows = torch.frombuffer(rows, dtype=torch.uint8).view(-1, 1 + 3 * 32 * 32)
        self.labels = rows[:, 0].long()
        self.images = rows[:, 1:].reshape(-1, 3, 32, 32)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i):
        image = self.images[i].float() / 127.5 - 1
        if self.train and torch.rand(()) < 0.5:
            image = image.flip(-1)
        return image, self.labels[i]
