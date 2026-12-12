"""
Data augmentation transforms for CAMUS dataset.
Uses Albumentations library for efficient augmentations.

Includes ultrasound-specific augmentations inspired by the GUDU paper
(Sfakianakis et al., 2023): probe-origin rotation, perspective transforms,
and CLAHE contrast enhancement.
"""

import os

import albumentations as A
from albumentations.pytorch import ToTensorV2
import cv2
import numpy as np
from typing import Dict, Optional, Tuple


# CAMUS dataset normalization constants.
# Images are already min-max normalized to [0, 1] in CAMUSDataset.__getitem__,
# so mean=0.5 / std=0.5 centers the data roughly around 0 with range [-1, 1].
# These are adequate defaults. For precise stats, run compute_dataset_statistics().
CAMUS_MEAN = 0.5
CAMUS_STD = 0.5

# CAMUSDataset has already scaled each frame to [0, 1], so Normalize must not divide by 255 again.
# Until 2026-11-07 it did (albumentations' default max_pixel_value=255): inputs reached the networks in
# about [-1, -0.992], which FP16 autocast reduces to about 17 grey levels. Every checkpoint trained before
# then depends on that; set CAMUS_LEGACY_INPUT_SCALE=1 to evaluate one of them as it was trained.
from .faults import active_faults

_FAULTS = active_faults()   # empty unless CAMUS_FAULTS is set (the fault ablation)
MAX_PIXEL_VALUE = (255.0 if os.environ.get('CAMUS_LEGACY_INPUT_SCALE') == '1' or 'input_scale' in _FAULTS
                   else 1.0)


def compute_dataset_statistics(
    root_dir: str,
    split: str = 'train',
    max_samples: int = 500,
) -> tuple:
    """
    Compute actual mean and std from CAMUS training images.

    Note: Since images are min-max normalized to [0, 1] per-image in
    CAMUSDataset.__getitem__, these statistics reflect the distribution
    AFTER per-image normalization. The result is typically close to
    mean=0.3-0.4, std=0.2-0.3 for ultrasound.

    Args:
        root_dir: Path to CAMUS dataset root.
        split: Dataset split.
        max_samples: Max number of samples for computation.

    Returns:
        Tuple of (mean, std).
    """
    from data.camus_dataset import CAMUSDataset

    dataset = CAMUSDataset(root_dir=root_dir, split=split, transform=None)
    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    count = 0

    n = min(len(dataset), max_samples)
    for i in range(n):
        img, _ = dataset[i]
        if hasattr(img, 'numpy'):
            img = img.numpy()
        img = img.astype(np.float64)
        pixel_sum += img.sum()
        pixel_sq_sum += (img ** 2).sum()
        count += img.size

    mean = pixel_sum / count
    std = np.sqrt(pixel_sq_sum / count - mean ** 2)
    return float(mean), float(std)


class ProbeOriginRotation(A.DualTransform):
    """
    Rotate image from the ultrasound probe origin (top-center) instead of
    the image center. This simulates different probe placements during
    echocardiographic acquisition.

    In the display orientation the sector apex is at the top centre. The arrays
    are nibabel's (x, y), so in array coordinates the apex is at column 0, middle
    row: (cv2 x, y) = (0, h // 2). Until 2026-11-07 the pivot was (w // 2, 0),
    the middle of the lateral edge, which made each rotation also a shift.

    Inspired by the GUDU paper (Sfakianakis et al., 2023).

    Args:
        limit: Maximum rotation angle in degrees (symmetric around 0).
        p: Probability of applying the transform.
    """

    def __init__(self, limit: int = 15, always_apply: bool = False, p: float = 0.5):
        super().__init__(always_apply=always_apply, p=p)
        self.limit = limit

    def apply(self, img: np.ndarray, angle: float = 0, **params) -> np.ndarray:
        h, w = img.shape[:2]
        center = (w // 2, 0) if 'pivot' in _FAULTS else (0, h // 2)  # the probe apex in (x, y) arrays
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(
            img, M, (w, h),
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    def apply_to_mask(self, mask: np.ndarray, angle: float = 0, **params) -> np.ndarray:
        h, w = mask.shape[:2]
        center = (w // 2, 0) if 'pivot' in _FAULTS else (0, h // 2)
        M = cv2.getRotationMatrix2D(center, angle, 1.0)
        return cv2.warpAffine(
            mask, M, (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0,
        )

    def get_params(self) -> dict:
        return {"angle": np.random.uniform(-self.limit, self.limit)}

    def get_transform_init_args_names(self) -> tuple:
        return ("limit",)


def get_train_transforms(
    img_size: Tuple[int, int] = (256, 256),
    mean: float = 0.5,
    std: float = 0.5
) -> A.Compose:
    """
    Get training augmentation pipeline.
    
    Includes:
    - Geometric transforms (flip, rotate, scale, shift)
    - Ultrasound-specific: probe-origin rotation, perspective (probe twisting)
    - Intensity transforms (brightness, contrast, CLAHE)
    - Elastic deformation (common in medical imaging)
    - Grid distortion
    
    Args:
        img_size: Target image size (H, W)
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        # Resize
        A.Resize(height=img_size[0], width=img_size[1]),
        
        # Geometric transforms. No flip: arrays are (x, y), so HorizontalFlip mirrored the depth axis and
        # put the apex at the bottom of about half the training images (until 2026-11-07), and a lateral
        # flip would break the apical-view convention. The fault ablation can put it back (data/faults.py).
        *([A.HorizontalFlip(p=0.5)] if 'flip' in _FAULTS else []),
        A.Affine(
            translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)},
            scale=(0.9, 1.1),
            rotate=(-15, 15),
            border_mode=0,  # cv2.BORDER_CONSTANT
            p=0.5
        ),

        # Ultrasound-specific augmentations (inspired by GUDU paper)
        ProbeOriginRotation(limit=15, p=0.3),
        A.Perspective(scale=(0.02, 0.05), p=0.3),

        # Elastic deformation - important for ultrasound
        A.ElasticTransform(
            alpha=120,
            sigma=6,
            p=0.3
        ),
        
        # Grid distortion
        A.GridDistortion(
            num_steps=5,
            distort_limit=0.3,
            p=0.3
        ),
        
        # Intensity transforms
        A.RandomBrightnessContrast(
            brightness_limit=0.2,
            contrast_limit=0.2,
            p=0.5
        ),

        # CLAHE for enhanced tissue contrast (ultrasound-specific)
        A.CLAHE(clip_limit=4.0, tile_grid_size=(8, 8), p=0.3),
        
        # Gaussian noise
        A.GaussNoise(
            std_range=(0.03, 0.1),
            p=0.3
        ),
        
        # Gaussian blur
        A.GaussianBlur(
            blur_limit=(3, 5),
            p=0.2
        ),
        
        # Speckle noise (common in ultrasound)
        A.MultiplicativeNoise(
            multiplier=(0.9, 1.1),
            per_channel=False,
            p=0.3
        ),
        
        # Normalize
        A.Normalize(mean=mean, std=std, max_pixel_value=MAX_PIXEL_VALUE),
        
        # Convert to tensor
        ToTensorV2()
    ])


def get_transforms(
    split: str = 'train',
    img_size: Tuple[int, int] = (256, 256),
    mean: float = 0.5,
    std: float = 0.5
) -> A.Compose:
    """
    Get transforms for specified split.
    
    Args:
        split: 'train', 'val', or 'test'
        img_size: Target image size
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Albumentations transform pipeline
    """
    if split == 'train':
        return get_train_transforms(img_size, mean, std)
    elif split in ('val', 'validation'):
        return get_val_transforms(img_size, mean, std)
    elif split == 'test':
        return get_test_transforms(img_size, mean, std)
    else:
        raise ValueError(f"Unknown split: {split}. Use 'train', 'val', or 'test'")

def get_val_transforms(
    img_size: Tuple[int, int] = (256, 256),
    mean: float = 0.5,
    std: float = 0.5
) -> A.Compose:
    """
    Get validation/inference transform pipeline.
    
    Only includes resize and normalization.
    
    Args:
        img_size: Target image size (H, W)
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.Normalize(mean=mean, std=std, max_pixel_value=MAX_PIXEL_VALUE),
        ToTensorV2()
    ])


def get_test_transforms(
    img_size: Tuple[int, int] = (256, 256),
    mean: float = 0.5,
    std: float = 0.5
) -> A.Compose:
    """
    Get test transform pipeline (same as validation).
    
    Args:
        img_size: Target image size (H, W)
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Albumentations Compose transform
    """
    return get_val_transforms(img_size, mean, std)


def get_tta_transforms(
    img_size: Tuple[int, int] = (256, 256),
    mean: float = 0.5,
    std: float = 0.5
) -> list:
    """
    Get Test-Time Augmentation transforms.
    
    Returns a list of transforms to apply during inference.
    Predictions should be aggregated (e.g., averaged).
    
    Args:
        img_size: Target image size (H, W)
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        List of Albumentations Compose transforms
    """
    base = A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.Normalize(mean=mean, std=std, max_pixel_value=MAX_PIXEL_VALUE),
        ToTensorV2()
    ])
    
    hflip = A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.HorizontalFlip(p=1.0),
        A.Normalize(mean=mean, std=std, max_pixel_value=MAX_PIXEL_VALUE),
        ToTensorV2()
    ])
    
    rotate_5 = A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.Rotate(limit=(5, 5), p=1.0),
        A.Normalize(mean=mean, std=std, max_pixel_value=MAX_PIXEL_VALUE),
        ToTensorV2()
    ])
    
    rotate_neg5 = A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.Rotate(limit=(-5, -5), p=1.0),
        A.Normalize(mean=mean, std=std, max_pixel_value=MAX_PIXEL_VALUE),
        ToTensorV2()
    ])
    
    scale_up = A.Compose([
        A.Resize(height=img_size[0], width=img_size[1]),
        A.RandomScale(scale_limit=(0.05, 0.05), p=1.0),
        A.CenterCrop(height=img_size[0], width=img_size[1]),
        A.Normalize(mean=mean, std=std, max_pixel_value=MAX_PIXEL_VALUE),
        ToTensorV2()
    ])
    
    return [base, hflip, rotate_5, rotate_neg5, scale_up]


class IntensityWindowTransform:
    """
    Custom transform for intensity windowing.
    Useful for enhancing specific tissue contrasts.
    """
    
    def __init__(self, window_center: float = 0.5, window_width: float = 1.0):
        self.window_center = window_center
        self.window_width = window_width
    
    def __call__(self, image: np.ndarray, **kwargs) -> np.ndarray:
        min_val = self.window_center - self.window_width / 2
        max_val = self.window_center + self.window_width / 2
        
        image = np.clip(image, min_val, max_val)
        image = (image - min_val) / (max_val - min_val + 1e-8)
        
        return image


class UltrasoundSpeckleNoise:
    """
    Custom transform for realistic ultrasound speckle noise.
    Models multiplicative noise characteristic of ultrasound.
    """
    
    def __init__(self, intensity: float = 0.1, p: float = 0.5):
        self.intensity = intensity
        self.p = p
    
    def __call__(self, image: np.ndarray, **kwargs) -> Dict:
        if np.random.random() > self.p:
            return {'image': image}
        
        # Rayleigh-distributed speckle noise
        noise = np.random.rayleigh(scale=self.intensity, size=image.shape)
        noisy_image = image * (1 + noise - noise.mean())
        noisy_image = np.clip(noisy_image, 0, 1)
        
        return {'image': noisy_image.astype(np.float32)}


def get_strong_augmentation(
    img_size: Tuple[int, int] = (256, 256),
    mean: float = 0.5,
    std: float = 0.5
) -> A.Compose:
    """
    Get strong augmentation pipeline for challenging training.
    
    Args:
        img_size: Target image size (H, W)
        mean: Normalization mean
        std: Normalization std
        
    Returns:
        Albumentations Compose transform
    """
    return A.Compose([
        # Resize
        A.Resize(height=img_size[0], width=img_size[1]),
        
        # Strong geometric transforms
        # HorizontalFlip removed: it mirrored the depth axis (see get_train_transforms).
        A.ShiftScaleRotate(
            shift_limit=0.2,
            scale_limit=0.2,
            rotate_limit=30,
            border_mode=0,
            p=0.7
        ),
        
        # Elastic deformation
        A.OneOf([
            A.ElasticTransform(alpha=150, sigma=8, p=1.0),
            A.GridDistortion(num_steps=6, distort_limit=0.4, p=1.0),
            A.OpticalDistortion(distort_limit=0.3, shift_limit=0.1, p=1.0),
        ], p=0.5),
        
        # Strong intensity transforms
        A.OneOf([
            A.RandomBrightnessContrast(brightness_limit=0.3, contrast_limit=0.3, p=1.0),
            A.RandomGamma(gamma_limit=(70, 130), p=1.0),
            A.CLAHE(clip_limit=4.0, p=1.0),
        ], p=0.5),
        
        # Noise and blur
        A.OneOf([
            A.GaussNoise(var_limit=(0.005, 0.02), p=1.0),
            A.GaussianBlur(blur_limit=(3, 7), p=1.0),
            A.MotionBlur(blur_limit=7, p=1.0),
        ], p=0.3),
        
        # Cutout/CoarseDropout
        A.CoarseDropout(
            max_holes=8,
            max_height=32,
            max_width=32,
            min_holes=1,
            min_height=8,
            min_width=8,
            fill_value=0,
            p=0.3
        ),
        
        # Normalize
        A.Normalize(mean=mean, std=std, max_pixel_value=MAX_PIXEL_VALUE),
        
        # Convert to tensor
        ToTensorV2()
    ])
