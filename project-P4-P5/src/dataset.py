"""
Dataset template for AgroPest-style detection dataset.

This is a minimal skeleton showing the expected output format for targets as used
by torchvision detection models: each item is (image, target) where `target` is
a dict with keys:
    - boxes: FloatTensor[N, 4] in (x1, y1, x2, y2)
    - labels: Int64Tensor[N]

Replace the placeholder implementations with dataset-specific parsing logic.
"""
from PIL import Image
import torch
from torch.utils.data import Dataset
import os


class AgroPestDataset(Dataset):
    def __init__(self, root, split='train', transforms=None):
        # root: dataset root folder. Implement your own layout parsing here.
        self.root = root
        self.split = split
        self.transforms = transforms

        # Placeholder: user should build a list of image files and annotations
        self.images = []
        # Example: collect all images under root/split/images
        images_dir = os.path.join(root, split, 'images')
        if os.path.isdir(images_dir):
            for fn in sorted(os.listdir(images_dir)):
                if fn.lower().endswith(('.jpg', '.png', '.jpeg')):
                    self.images.append(os.path.join(images_dir, fn))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = self.images[idx]
        img = Image.open(img_path).convert('RGB')
        # Placeholder target: empty target (no objects)
        target = {}
        target['boxes'] = torch.zeros((0, 4), dtype=torch.float32)
        target['labels'] = torch.zeros((0,), dtype=torch.int64)

        if self.transforms:
            img = self.transforms(img)
        else:
            from torchvision.transforms import ToTensor
            img = ToTensor()(img)

        return img, target
