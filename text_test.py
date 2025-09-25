import torch
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification

# =====================================================
# 0. Configuration
# =====================================================
model_save_path = r"C:\Users\Asus\OneDrive\Desktop\NLP\bert_rumor_model"
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =====================================================
# 1. Load model and tokenizer
# =====================================================
tokenizer = DistilBertTokenizer.from_pretrained(model_save_path)
model = DistilBertForSequenceClassification.from_pretrained(model_save_path)
model.to(device)
model.eval()

print("✅ Model loaded successfully!\n")
print("Type 'exit' to quit.\n")

# =====================================================
# 2. Interactive loop
# =====================================================
while True:
    text = input("📝 Enter news text: ")
    if text.lower() == "exit":
        print("👋 Exiting...")
        break

    # Tokenize input
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    ).to(device)

    # Make prediction
    with torch.no_grad():
        outputs = model(**inputs)
        pred_class = torch.argmax(outputs.logits, dim=1).item()

    label = "REAL" if pred_class == 1 else "FAKE"
    print(f"📰 Prediction: {label}\n")
