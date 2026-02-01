import sqlite3
import pandas as pd
import xgboost as xgb
import joblib

# --- 1. Connect to your SQLite database ---
# Replace with the path to your .db file
db_path = "cell_towers.db"
conn = sqlite3.connect(db_path)

# --- 2. Your SQL SELECT statement ---
with open("o2+vodafone.sql", "r") as f:
    sql_query = f.read()

# --- 3. Load data into a Pandas DataFrame ---
df = pd.read_sql_query(sql_query, conn)

# --- 4. Export to CSV ---
output_file = "o2+vodafone_towers.csv"
df.to_csv(output_file, index=False)

print(f"Data exported successfully to {output_file}")

# --- 5. Close the connection ---
conn.close()





print("=== Starting Provider Prediction Script ===")

# --- 1. Load new towers CSV (unknown providers) ---
print("Loading new tower data from CSV...")
new_df = pd.read_csv("o2+vodafone_towers.csv")
print(f"Loaded {len(new_df)} rows")


# --- 3. Load trained booster and encoder ---
print("Loading trained model and label encoder...")
booster = xgb.Booster()
booster.load_model("tower_provider_model.json")
encoder = joblib.load("label_encoder.pkl")
provider_names = list(encoder.classes_)
print("Providers recognized by model:", provider_names)

# --- 4. Run predictions ---
print("Running predictions...")
dnew = xgb.DMatrix(new_df)
y_proba = booster.predict(dnew)

# --- 5. Convert probabilities to DataFrame with provider names ---
proba_df = pd.DataFrame(y_proba, columns=provider_names)

# Attach tower_id if available
if "tower_id" in new_df.columns:
    proba_df["tower_id"] = new_df["tower_id"]

# --- 6. Pick the most likely provider per tower ---
proba_df["predicted_provider"] = proba_df[provider_names].idxmax(axis=1)

# --- 7. Print sample results ---
print("\n=== Sample Predictions ===")
print(proba_df.head(10))

# --- 8. Print summary counts ---
print("\n=== Prediction Summary ===")
counts = proba_df["predicted_provider"].value_counts()
for provider, count in counts.items():
    print(f"{provider}: {count} towers")

# --- 9. Save results ---
output_file = "predicted_providers.csv"
proba_df.to_csv(output_file, index=False)
print(f"\nPredictions saved to {output_file}")
print("=== Script Finished ===")
