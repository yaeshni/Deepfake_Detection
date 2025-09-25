import os
import torch
import torch.nn as nn
from torchvision import models, datasets, transforms
from torch.utils.data import DataLoader
from PIL import Image

def test():
    # Device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Using device:", device)

    # Paths
    test_dir = os.path.join(os.getcwd(), "Dataset", "Test")   # Your test dataset
    model_path = os.path.join(os.getcwd(), "models", "resnet18_fake_real.pth")

    # Parameters
    batch_size = 32
    img_size = 128

    # Transform (must match validation transforms in train.py)
    test_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
    ])

    # Dataset & DataLoader
    test_dataset = datasets.ImageFolder(root=test_dir, transform=test_transform)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    classes = test_dataset.classes
    print("Dataset classes:", classes)

    # Model
    model = models.resnet18(weights=None)  # initialize same architecture
    model.fc = nn.Linear(model.fc.in_features, len(classes))
    model.load_state_dict(torch.load(model_path, map_location=device))
    model = model.to(device)
    model.eval()

    # Evaluate
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

    acc = 100 * correct / total
    print(f"✅ Test Accuracy: {acc:.2f}%")

    # Predict on a single image
    def predict_image(image_path):
        image = Image.open(image_path).convert("RGB")
        input_tensor = test_transform(image).unsqueeze(0).to(device)
        with torch.no_grad():
            output = model(input_tensor)
            _, predicted = torch.max(output, 1)
        return classes[predicted.item()]

    # Example: change this path to an image from your Test set
    sample_path = os.path.join(test_dir, classes[0], os.listdir(os.path.join(test_dir, classes[0]))[0])
    print("Prediction on sample image:", predict_image(sample_path))

if __name__ == "__main__":
    test()
