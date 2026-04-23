import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder
from pathlib import Path


# ImageNet statistics used throughout (Section 3.2.1)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD  = (0.229, 0.224, 0.225)


def normalize_image(img_tensor):
    """
    Eq. 1: N_img = I_orig / 255
    Scales pixel intensities from [0,255] to [0,1].
    Then applies ImageNet channel-wise z-score normalisation.
    Args:
        img_tensor : (C, H, W) float tensor in [0, 1]
    Returns:
        normalised  : (C, H, W) float tensor
    """
    normalizer = T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    return normalizer(img_tensor)


def get_base_transform(image_size=224):
    """
    Base transform: resize -> tensor -> Eq. 1 normalisation.
    Used for val/test splits (no augmentation).
    """
    return T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),                          # [0,255] -> [0,1]
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def get_dataloader(data_dir, split, batch_size=32,
                   image_size=224, num_workers=4,
                   augment=False):
    """
    Build DataLoader for train / val / test split.

    Args:
        data_dir   : root processed data directory
        split      : 'train' | 'val' | 'test'
        batch_size : mini-batch size
        image_size : resize target (default 224)
        num_workers: DataLoader workers
        augment    : if True apply augmentation (train only)
    Returns:
        loader : DataLoader
        dataset: ImageFolder
    """
    from preprocessing.augmentation import get_train_transform

    split_dir = Path(data_dir) / split
    if not split_dir.exists():
        raise FileNotFoundError(
            f'Split directory not found: {split_dir}\n'
            f'Run: python data/prepare_dataset.py first.'
        )

    transform = (
        get_train_transform(image_size)
        if (augment and split == 'train')
        else get_base_transform(image_size)
    )

    dataset = ImageFolder(root=str(split_dir), transform=transform)
    loader  = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == 'train'),
        num_workers=num_workers,
        pin_memory=True,
        drop_last=(split == 'train'),
    )
    return loader, dataset


def compute_dataset_stats(data_dir, split='train',
                           image_size=224, batch_size=64):
    """
    Compute per-channel mean and std of a split.
    Used to verify normalisation quality.
    """
    transform = T.Compose([
        T.Resize((image_size, image_size)),
        T.ToTensor(),
    ])
    dataset = ImageFolder(root=str(Path(data_dir)/split),
                          transform=transform)
    loader  = DataLoader(dataset, batch_size=batch_size,
                         shuffle=False, num_workers=2)

    mean = torch.zeros(3)
    std  = torch.zeros(3)
    n    = 0

    for imgs, _ in loader:
        b = imgs.shape[0]
        mean += imgs.mean(dim=[0,2,3]) * b
        std  += imgs.std(dim=[0,2,3])  * b
        n    += b

    mean /= n
    std  /= n
    print(f'Dataset stats ({split}):  mean={mean.tolist()}  std={std.tolist()}')
    return mean.tolist(), std.tolist()
