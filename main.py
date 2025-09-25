from load_dataset import get_dataloaders

def main():
    # Load dataset
    train_loader, val_loader, test_loader, classes = get_dataloaders(batch_size=32, img_size=128)

    # Print dataset info
    print("Classes:", classes)
    print("Train samples:", len(train_loader.dataset))
    print("Validation samples:", len(val_loader.dataset))
    print("Test samples:", len(test_loader.dataset))

    # Check one batch from training data
    images, labels = next(iter(train_loader))
    print("Batch of images shape:", images.shape)
    print("Batch of labels shape:", labels.shape)

if __name__ == "__main__":
    print("✅ Running main.py...")   # add this debug line
    main()
