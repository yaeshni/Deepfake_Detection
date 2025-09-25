import os
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score
from transformers import DistilBertTokenizer, DistilBertForSequenceClassification
from torch.optim import AdamW
from transformers import get_linear_schedule_with_warmup
from tqdm import tqdm
from torch.nn import CrossEntropyLoss

# =====================================================
# 0. Configuration
# =====================================================
dataset_path = r"C:\Users\Asus\OneDrive\Desktop\NLP\Dataset\News _dataset"
model_save_path = r"C:\Users\Asus\OneDrive\Desktop\NLP\bert_rumor_model"
batch_size = 8        # Safe for GTX 1650
max_length = 128      # Shorter sequences = faster training
epochs = 3
learning_rate = 2e-5

# =====================================================
# 1. Load Dataset
# =====================================================
print("📂 Loading dataset...")
files = os.listdir(dataset_path)
print(f"📁 Files in dataset folder: {files}")

fake_df = pd.read_csv(os.path.join(dataset_path, "Fake.csv"))
real_df = pd.read_csv(os.path.join(dataset_path, "True.csv"))

fake_df["label"] = 0
real_df["label"] = 1

df = pd.concat([fake_df, real_df], axis=0).reset_index(drop=True)
print(f"✅ Dataset loaded. Total samples: {len(df)}")
print("Distribution:\n", df["label"].value_counts())

# Split into train/test
train_df, test_df = train_test_split(
    df, test_size=0.2, stratify=df["label"], random_state=42
)
print(f"📝 Train samples: {len(train_df)} | Test samples: {len(test_df)}")

# =====================================================
# 2. Tokenizer
# =====================================================
print("🔄 Tokenizing data...")
tokenizer = DistilBertTokenizer.from_pretrained("distilbert-base-uncased")

train_encodings = tokenizer(
    list(train_df["text"]),
    truncation=True,
    padding=True,
    max_length=max_length,
    return_tensors="pt"
)

test_encodings = tokenizer(
    list(test_df["text"]),
    truncation=True,
    padding=True,
    max_length=max_length,
    return_tensors="pt"
)

train_labels = torch.tensor(train_df["label"].values)
test_labels = torch.tensor(test_df["label"].values)

# =====================================================
# 3. Dataset + DataLoader
# =====================================================
class RumorDataset(Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels = labels

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {key: val[idx] for key, val in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item

train_dataset = RumorDataset(train_encodings, train_labels)
test_dataset = RumorDataset(test_encodings, test_labels)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=batch_size)

# =====================================================
# 4. Model + Device
# =====================================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"🚀 Using device: {device}")

model = DistilBertForSequenceClassification.from_pretrained(
    "distilbert-base-uncased", num_labels=2
)
model.to(device)

optimizer = AdamW(model.parameters(), lr=learning_rate)

# =====================================================
# 5. Scheduler
# =====================================================
total_steps = len(train_loader) * epochs
scheduler = get_linear_schedule_with_warmup(
    optimizer,
    num_warmup_steps=int(0.1 * total_steps),
    num_training_steps=total_steps
)

# =====================================================
# 6. Weighted Loss (handle imbalance)
# =====================================================
class_counts = df["label"].value_counts()
weights = torch.tensor([1/class_counts[0], 1/class_counts[1]], dtype=torch.float).to(device)
loss_fn = CrossEntropyLoss(weight=weights)

# =====================================================
# 7. Training
# =====================================================
scaler = torch.amp.GradScaler(device=device)  # updated for PyTorch 2.x
best_f1 = 0

print("\n🎯 Starting training...\n")
for epoch in range(epochs):
    model.train()
    loop = tqdm(train_loader, desc=f"Epoch {epoch+1}/{epochs}", leave=True)
    total_loss = 0

    for batch in loop:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda"):
            outputs = model(input_ids, attention_mask=attention_mask)
            loss = loss_fn(outputs.logits, labels)

        scaler.scale(loss).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        total_loss += loss.item()
        loop.set_postfix(loss=loss.item())

    avg_loss = total_loss / len(train_loader)
    print(f"\n📉 Epoch {epoch+1} | Avg Training Loss: {avg_loss:.4f}")

    # ========== Validation ==========
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for batch in test_loader:
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            with torch.amp.autocast(device_type="cuda"):
                outputs = model(input_ids, attention_mask=attention_mask)
            preds = torch.argmax(outputs.logits, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    print(f"✅ Validation Accuracy: {acc:.4f} | F1 Score: {f1:.4f}")

    # Save best model
    if f1 > best_f1:
        best_f1 = f1
        model.save_pretrained(model_save_path)
        tokenizer.save_pretrained(model_save_path)
        print(f"💾 Best model saved with F1 = {best_f1:.4f}")

print("\n🎉 Training finished. Best F1 Score:", best_f1)
