import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from PIL import Image
import numpy as np

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def get_train_transform(image_size=224):
    """
    Section 3.2.2 augmentation pipeline:
      - Horizontal + vertical flip
      - Random rotation up to 30 degrees  (Eq. 2)
      - Random zoom/crop 90-110 %
      - Color jitter
      - Normalisation (Eq. 1)
    """
    return T.Compose([
        T.Resize((int(image_size * 1.1), int(image_size * 1.1))),
        T.RandomCrop(image_size),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomRotation(degrees=30),         # Eq. 2 rotation
        T.RandomResizedCrop(
            size=image_size,
            scale=(0.90, 1.10),               # zoom 90-110%
            ratio=(0.95, 1.05),
        ),
        T.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.1,
            hue=0.05,
        ),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_ssl_transform(image_size=224):
    """
    Stronger augmentation for SimCLR contrastive pairs.
    Returns two differently-augmented views of the same image.
    """
    color_jitter = T.ColorJitter(0.4, 0.4, 0.4, 0.1)
    base = T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.RandomVerticalFlip(p=0.5),
        T.RandomApply([color_jitter], p=0.8),
        T.RandomGrayscale(p=0.2),
        T.GaussianBlur(kernel_size=23, sigma=(0.1, 2.0)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return TwoViewTransform(base)


def get_mae_transform(image_size=224):
    """
    Light augmentation for MAE pre-training.
    MAE paper uses only random crop + horizontal flip.
    """
    return T.Compose([
        T.RandomResizedCrop(image_size, scale=(0.2, 1.0)),
        T.RandomHorizontalFlip(p=0.5),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class TwoViewTransform:
    """
    Applies the same base transform twice independently
    to produce two augmented views for SimCLR.
    """
    def __init__(self, transform):
        self.transform = transform

    def __call__(self, x):
        return self.transform(x), self.transform(x)


def rotation_matrix(theta_deg):
    """
    Eq. 2: 2D rotation matrix for angle theta (degrees).
    A = [[cos(theta), -sin(theta)],
         [sin(theta),  cos(theta)]]
    Used for documentation / verification only;
    torchvision.RandomRotation applies this implicitly.

    Args:
        theta_deg : rotation angle in degrees
    Returns:
        A : (2,2) numpy rotation matrix
    """
    theta = np.radians(theta_deg)
    return np.array([
        [np.cos(theta), -np.sin(theta)],
        [np.sin(theta),  np.cos(theta)],
    ])
