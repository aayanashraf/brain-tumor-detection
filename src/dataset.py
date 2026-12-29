import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from src import config

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def get_transforms():
    train_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    eval_tf = transforms.Compose([
        transforms.Grayscale(num_output_channels=3),
        transforms.Resize((config.IMG_SIZE, config.IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    return train_tf, eval_tf


def get_dataloaders():
    train_tf, eval_tf = get_transforms()

    full_train = datasets.ImageFolder(config.TRAIN_DIR, transform=train_tf)
    test_ds = datasets.ImageFolder(config.TEST_DIR, transform=eval_tf)

    val_size = int(len(full_train) * config.VAL_SPLIT)
    train_size = len(full_train) - val_size
    generator = torch.Generator().manual_seed(config.SEED)
    train_ds, val_ds = random_split(full_train, [train_size, val_size], generator=generator)

    # Validation should use eval transforms (no augmentation)
    val_ds.dataset = datasets.ImageFolder(config.TRAIN_DIR, transform=eval_tf)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
                              num_workers=config.NUM_WORKERS, pin_memory=True)
    val_loader = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                            num_workers=config.NUM_WORKERS, pin_memory=True)
    test_loader = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                             num_workers=config.NUM_WORKERS, pin_memory=True)

    return train_loader, val_loader, test_loader, full_train.classes
