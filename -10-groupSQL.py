import sqlite3

def run_sql_script(db_path, sql_file):
    # Connect to the SQLite database (creates file if it doesn't exist)
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()

    # Read the SQL script from file
    with open(sql_file, 'r', encoding='utf-8') as f:
        sql_script = f.read()

    # Execute the SQL script
    cursor.executescript(sql_script)

    # Commit changes and close connection
    conn.commit()
    conn.close()
    print(f"Executed {sql_file} on {db_path}")

if __name__ == "__main__":
    run_sql_script("cell_towers.db", "groupUnits.sql")
