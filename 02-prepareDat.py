import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
import pandas as pd
from lib import test_diagnostics, collate_fn, criterion

# --- 1. Load CSV ---
df = pd.read_csv("cell_towers.csv")

# Drop rows with any NULL/NaN values
df = df.dropna()

# --- 2. Prepare sequences per group ---
features = ["safety_distance", "vertical_safety_distance", "mount_height", "mount_direction"]
provider_cols = ["provider_telekom", "provider_vodafone", "provider_telefonica", "provider_1und1"]

grouped, labels = [], []
for gid, group in df.groupby("group_id"):
    X = group[features].values
    y = group[provider_cols].iloc[0].idxmax()  # provider column with 1
    grouped.append(torch.tensor(X, dtype=torch.float32))
    labels.append(provider_cols.index(y))

# --- 3. Dataset class ---
class GroupDataset(Dataset):
    def __init__(self, sequences, labels):
        self.sequences = sequences
        self.labels = labels

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.labels[idx]



dataset = GroupDataset(grouped, labels)

# --- 4. Train/test split (90/10) ---
train_size = int(0.9 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=64, collate_fn=collate_fn, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=64, collate_fn=collate_fn)

# --- 5. Define LSTM model ---
class GroupLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)   # h_n: (1, batch, hidden_dim)
        out = self.fc(h_n.squeeze(0))  # (batch, num_classes)
        return out

model = GroupLSTM(input_dim=len(features), hidden_dim=64, num_classes=len(provider_cols))


optimizer = optim.Adam(model.parameters(), lr=0.001)

# --- 6. Training loop with tqdm ---
num_epochs = 12
for epoch in range(num_epochs):
    model.train()
    train_loss, correct, total = 0, 0, 0

    with tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}") as pbar:
        for X_batch, y_batch in pbar:
            optimizer.zero_grad()
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * y_batch.size(0)
            _, predicted = outputs.max(1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

            pbar.set_postfix(loss=loss.item())

    avg_loss = train_loss / total
    acc = correct / total
    print(f"Train Loss: {avg_loss:.4f}, Train Acc: {acc:.4f}")

    # --- 7. Evaluation on test set ---
    model.eval()
    test_loss, correct, total = 0, 0, 0
    with torch.no_grad():
        for X_batch, y_batch in test_loader:
            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)
            test_loss += loss.item() * y_batch.size(0)
            _, predicted = outputs.max(1)
            correct += (predicted == y_batch).sum().item()
            total += y_batch.size(0)

    avg_test_loss = test_loss / total
    test_acc = correct / total
    print(f"Test Loss: {avg_test_loss:.4f}, Test Acc: {test_acc:.4f}")

# Assuming you already have: test_dataset, collate_fn, model, provider_cols, features

criterion = nn.CrossEntropyLoss()




if test_acc < 0.95:
    # Run diagnostics
    test_diagnostics(test_dataset, model, provider_cols)

# After training loop finishes
torch.save(model.state_dict(), "provider_model.pth")
print("Model saved to provider_model.pth")
