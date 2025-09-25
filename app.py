from flask import Flask, render_template, request
from PIL import Image
import torch
import torch.nn as nn
from torchvision import models, transforms
import os

# Hugging Face transformers for text
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

app = Flask(__name__)

# ---------------- IMAGE MODEL ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Load ResNet18 model
model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
model.fc = nn.Linear(model.fc.in_features, 2)

# Correct path to your ResNet18 weights
model_path = r"C:\Users\Asus\OneDrive\Desktop\NLP\models\resnet18_fake_real.pth"
model.load_state_dict(torch.load(model_path, map_location=device))
model.to(device)
model.eval()

image_classes = ['Fake', 'Real']

UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------- TEXT MODEL ----------------
text_model_path = r"C:\Users\Asus\OneDrive\Desktop\NLP\bert_rumor_model"
tokenizer = DistilBertTokenizer.from_pretrained(text_model_path)
text_model = DistilBertForSequenceClassification.from_pretrained(text_model_path)
text_model.to(device)
text_model.eval()

# ---------------- ROUTES ----------------
@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")

# Image prediction
@app.route("/predict/image", methods=["POST"])
def predict_image():
    if "file" not in request.files:
        return "No file uploaded", 400
    file = request.files["file"]
    if file.filename == "":
        return "No selected file", 400

    file_path = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(file_path)

    image = Image.open(file_path).convert("RGB")
    transform = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])
    img_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img_tensor)
        _, pred = torch.max(outputs, 1)
        prediction = image_classes[pred.item()]

    return render_template("index.html", image_prediction=prediction, image_path=file_path)

# Text prediction
@app.route("/predict/text", methods=["POST"])
def predict_text():
    user_text = request.form.get("user_text")
    if not user_text:
        return "No text provided", 400

    inputs = tokenizer(
        user_text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)

    with torch.no_grad():
        outputs = text_model(**inputs)
        pred_class = torch.argmax(outputs.logits, dim=1).item()
        prediction = "Real" if pred_class == 1 else "Fake"

    return render_template("index.html", text_prediction=prediction, user_text=user_text)

if __name__ == "__main__":
    app.run(debug=True)
