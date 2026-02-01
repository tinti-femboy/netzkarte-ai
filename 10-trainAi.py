import sqlite3
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.nn.utils.rnn import pad_sequence
from tqdm import tqdm
from datetime import datetime

# -----------------------------
# Config
# -----------------------------
DB_PATH = "cell_towers.db"                   # <-- your SQLite database path
MODEL_PATH = "provider_model.pth"       # <-- trained weights saved earlier
BATCH_SIZE = 64
HIDDEN_DIM = 64
FEATURES = ["safety_distance", "vertical_safety_distance", "mount_height", "mount_direction"]
PROVIDER_NAMES = ["Telekom", "Vodafone", "Telefonica", "1und1"]

# -----------------------------
# Model (same architecture as training)
# -----------------------------
class GroupLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)   # h_n: (1, batch, hidden_dim)
        out = self.fc(h_n.squeeze(0))  # (batch, num_classes)
        return out

# -----------------------------
# SQL: pull only ambiguous groups per your filter
# -----------------------------
QUERY = """
SELECT su.safety_distance,
       su.vertical_safety_distance,
       su.group_id,
       sg.mount_height,
       sg.mount_direction,
       t.provider_telekom,
       t.provider_vodafone,
       t.provider_telefonica,
       t.provider_1und1
FROM sending_units AS su
INNER JOIN sending_unit_groups AS sg
    ON su.group_id = sg.group_id
INNER JOIN towers AS t
    ON sg.tower_fid = t.fid
WHERE NOT (
    (t.provider_1und1 = 1 AND t.provider_telefonica = 0 AND t.provider_vodafone = 0 AND t.provider_telekom = 0)
 OR (t.provider_telefonica = 1 AND t.provider_1und1 = 0 AND t.provider_vodafone = 0 AND t.provider_telekom = 0)
 OR (t.provider_vodafone = 1 AND t.provider_1und1 = 0 AND t.provider_telefonica = 0 AND t.provider_telekom = 0)
 OR (t.provider_telekom = 1 AND t.provider_1und1 = 0 AND t.provider_telefonica = 0 AND t.provider_vodafone = 0)
);
"""

# -----------------------------
# Load data from DB
# -----------------------------
conn = sqlite3.connect(DB_PATH)
df = pd.read_sql_query(QUERY, conn)

# Drop rows with NULL/NaN to avoid NaNs in the model
df = df.dropna(subset=FEATURES)

# -----------------------------
# Build sequences per group_id
# -----------------------------
group_sequences = []
group_ids = []

for gid, group in df.groupby("group_id"):
    X = group[FEATURES].values
    if X.shape[0] == 0:
        continue
    group_sequences.append(torch.tensor(X, dtype=torch.float32))
    group_ids.append(int(gid))

print(f"Ambiguous groups found: {len(group_ids)}")

# -----------------------------
# Dataset and DataLoader
# -----------------------------
class GroupDataset(Dataset):
    def __init__(self, sequences, group_ids):
        self.sequences = sequences
        self.group_ids = group_ids

    def __len__(self):
        return len(self.sequences)

    def __getitem__(self, idx):
        return self.sequences[idx], self.group_ids[idx]

def collate_fn(batch):
    sequences, gids = zip(*batch)
    padded = pad_sequence(sequences, batch_first=True)  # (batch, max_len, feature_dim)
    gids = torch.tensor(gids, dtype=torch.long)
    return padded, gids

dataset = GroupDataset(group_sequences, group_ids)
loader = DataLoader(dataset, batch_size=BATCH_SIZE, collate_fn=collate_fn, shuffle=False)

# -----------------------------
# Load trained model for inference
# -----------------------------
model = GroupLSTM(input_dim=len(FEATURES), hidden_dim=HIDDEN_DIM, num_classes=len(PROVIDER_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
model.eval()

# -----------------------------
# Predict providers with full probability distribution
# -----------------------------
all_preds = []

with torch.no_grad():
    for X_batch, gid_batch in tqdm(loader, desc="Predicting"):
        logits = model(X_batch)                   # (batch, num_classes)
        probs = torch.softmax(logits, dim=1)      # convert to probabilities
        conf, pred_idx = probs.max(dim=1)         # top class and confidence
        for i in range(X_batch.size(0)):
            prob_vector = probs[i].tolist()
            all_preds.append({
                "group_id": int(gid_batch[i].item()),
                "telekom_prob": prob_vector[0],
                "vodafone_prob": prob_vector[1],
                "telefonica_prob": prob_vector[2],
                "und1_prob": prob_vector[3],
                "estimated_provider": PROVIDER_NAMES[int(pred_idx[i].item())],
                "certainty": float(conf[i].item())
            })

# -----------------------------
# Write results to SQLite (upsert)
# -----------------------------
create_table_sql = """
CREATE TABLE IF NOT EXISTS provider_estimates (
    group_id INTEGER PRIMARY KEY,
    telekom_prob REAL NOT NULL,
    vodafone_prob REAL NOT NULL,
    telefonica_prob REAL NOT NULL,
    und1_prob REAL NOT NULL,
    estimated_provider TEXT NOT NULL,
    certainty REAL NOT NULL,
    method TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (group_id) REFERENCES sending_unit_groups (group_id) ON DELETE CASCADE
);
"""
conn.execute(create_table_sql)
conn.commit()

insert_sql = """
INSERT OR REPLACE INTO provider_estimates (
    group_id, telekom_prob, vodafone_prob, telefonica_prob, und1_prob,
    estimated_provider, certainty, method, created_at
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
"""

now_str = datetime.utcnow().isoformat()
method_tag = "LSTM_sequence_v2"

with conn:
    for rec in tqdm(all_preds, desc="Writing to DB"):
        conn.execute(
            insert_sql,
            (
                rec["group_id"],
                rec["telekom_prob"],
                rec["vodafone_prob"],
                rec["telefonica_prob"],
                rec["und1_prob"],
                rec["estimated_provider"],
                rec["certainty"],
                method_tag,
                now_str
            )
        )

conn.close()
print("Done. Provider estimates with full probability distribution written to 'provider_estimates' table.")
