import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


def get_dataloaders(batch_size=32, img_size=128, num_workers=2):
    """
    Loads the Train, Validation, and Test datasets
    and returns corresponding DataLoaders + class names.
    """

    # Image transforms
    transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),   # resize images
        transforms.ToTensor(),                     # convert to tensor
        transforms.Normalize((0.5, 0.5, 0.5),      # normalize for RGB
                             (0.5, 0.5, 0.5))
    ])

    # Dataset paths
    data_dir = "Dataset"   # <- your folder is named Dataset (capital D!)
    train_dir = f"{data_dir}/Train"
    val_dir = f"{data_dir}/Validation"
    test_dir = f"{data_dir}/Test"

    # Load datasets
    train_dataset = datasets.ImageFolder(root=train_dir, transform=transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=transform)
    test_dataset = datasets.ImageFolder(root=test_dir, transform=transform)

    # DataLoaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    return train_loader, val_loader, test_loader, train_dataset.classes


if __name__ == "__main__":
    train_loader, val_loader, test_loader, classes = get_dataloaders()
    print("Classes:", classes)
    print("Train samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))
