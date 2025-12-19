import sqlite3
conn = sqlite3.connect("ezconst.db")
print("--- USERS ---")
for row in conn.execute("SELECT * FROM users"):
    print(row)
print("\n--- LEADS ---")
for row in conn.execute("SELECT * FROM leads"):
    print(row)