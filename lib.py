import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.nn.utils.rnn import pad_sequence

criterion = nn.CrossEntropyLoss()

def collate_fn(batch):
    sequences, labels = zip(*batch)
    padded = pad_sequence(sequences, batch_first=True)  # (batch, max_len, feature_dim)
    labels = torch.tensor(labels)
    return padded, labels

def test_diagnostics(test_dataset, model, provider_cols, batch_size=32):
    test_loader = DataLoader(test_dataset, batch_size=batch_size, collate_fn=collate_fn)
    print(f"Test dataset size: {len(test_dataset)} groups")

    model.eval()
    with torch.no_grad():
        for batch_idx, (X_batch, y_batch) in enumerate(test_loader):
            print(f"\n--- Batch {batch_idx+1} ---")
            print(f"Batch size: {X_batch.size(0)}")
            print(f"Sequence shape: {X_batch.shape}")  # (batch, max_len, feature_dim)
            print(f"Labels: {y_batch.tolist()}")

            # Check label validity
            if not torch.all((y_batch >= 0) & (y_batch < len(provider_cols))):
                print("⚠️ Invalid label detected!")

            # Forward pass
            outputs = model(X_batch)
            print(f"Outputs shape: {outputs.shape}")
            print(f"Outputs sample: {outputs[0].tolist()}")

            # Check for NaN/Inf in outputs
            if torch.isnan(outputs).any():
                print("⚠️ NaN detected in outputs!")
            if torch.isinf(outputs).any():
                print("⚠️ Inf detected in outputs!")

            # Loss calculation
            loss = criterion(outputs, y_batch)
            print(f"Loss value: {loss.item()}")

            if torch.isnan(loss):
                print("⚠️ Loss is NaN!")
            if torch.isinf(loss):
                print("⚠️ Loss is Inf!")

            # Only run diagnostics on first few batches
            if batch_idx >= 2:
                break
