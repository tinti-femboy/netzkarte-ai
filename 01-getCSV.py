import sqlite3
import pandas as pd

# --- 1. Connect to your SQLite database ---
# Replace with the path to your .db file
db_path = "cell_towers.db"
conn = sqlite3.connect(db_path)

# --- 2. Your SQL SELECT statement ---
with open("SQL-SELECT.sql", "r") as f:
    sql_query = f.read()

# --- 3. Load data into a Pandas DataFrame ---
df = pd.read_sql_query(sql_query, conn)

# --- 4. Export to CSV ---
output_file = "cell_towers.csv"
df.to_csv(output_file, index=False)

print(f"Data exported successfully to {output_file}")

# --- 5. Close the connection ---
conn.close()
