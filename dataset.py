import os
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from pathlib import Path
import albumentations as A
from albumentations.pytorch import ToTensorV2

class SurgicalDataset(Dataset):
    # UPDATED MAPPING WITH 'Removed Tissue'
    CLASS_MAP = {
        # Name              # ID    # RGB Color
        "background":      {"id": 0, "color": [0, 0, 0]},
        
        "Illiac Artery":   {"id": 1, "color": [182, 33, 49]},
        "Illiac Vein":     {"id": 2, "color": [146, 170, 187]},
        "Obturator Nerve": {"id": 3, "color": [254, 85, 103]},
        "instrument":      {"id": 4, "color": [144, 155, 48]},
        "ovary":           {"id": 5, "color": [113, 88, 44]},
        "uterine artery":  {"id": 6, "color": [115, 51, 128]},
        "uterus":          {"id": 7, "color": [91, 209, 88]},
        
        # NEW CLASS
        "Removed Tissue":  {"id": 8, "color": [61, 61, 245]}, 
    }

    def __init__(self, root_dir, image_size=(256, 256), augment=True):
        self.root_dir = Path(root_dir)
        self.image_size = image_size
        self.augment = augment
        
        self.images_dir = self.root_dir / "images"
        self.masks_dir = self.root_dir / "masks"
        
        self.images = []
        self.masks = []
        
        # Robust pairing logic
        all_masks = sorted(list(self.masks_dir.glob("*.png")))
        for mask_path in all_masks:
            stem = mask_path.stem 
            img_candidates = list(self.images_dir.glob(f"{stem}.*"))
            if len(img_candidates) > 0:
                self.images.append(str(img_candidates[0]))
                self.masks.append(str(mask_path))
            else:
                print(f"Warning: Mask {stem} found but no matching image!")

        print(f"Dataset loaded: {len(self.images)} pairs found with 9 classes.")

        # Transforms
        self.transform = A.Compose([
            A.Resize(image_size[0], image_size[1]),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.1),
            A.Rotate(limit=20, p=0.5),
            A.ColorJitter(brightness=0.2, contrast=0.2, p=0.3),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])
        
        self.val_transform = A.Compose([
            A.Resize(image_size[0], image_size[1]),
            A.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
            ToTensorV2(),
        ])

    def encode_mask(self, mask_rgb):
        mask_id = np.zeros(mask_rgb.shape[:2], dtype=np.longlong)
        
        for name, info in self.CLASS_MAP.items():
            target_id = info["id"]
            if target_id == 0: continue 
            
            color = np.array(info["color"])
            
            # Tolerance of 15 handles slight color shifts
            diff = np.sum(np.abs(mask_rgb - color), axis=-1)
            mask_id[diff < 15] = target_id
            
        return mask_id

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = cv2.imread(self.images[idx])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        mask_rgb = cv2.imread(self.masks[idx])
        mask_rgb = cv2.cvtColor(mask_rgb, cv2.COLOR_BGR2RGB)
        
        mask_label = self.encode_mask(mask_rgb)

        transforms = self.transform if self.augment else self.val_transform
        augmented = transforms(image=image, mask=mask_label)
        
        return augmented["image"], augmented["mask"].long()