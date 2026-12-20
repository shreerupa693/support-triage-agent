import sqlite3
from datetime import datetime, timedelta

DB_PATH = "support.db"

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS customers (
            customer_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            email TEXT NOT NULL,
            tier TEXT NOT NULL
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS orders (
            order_id TEXT PRIMARY KEY,
            customer_id TEXT NOT NULL,
            item_name TEXT NOT NULL,
            amount REAL NOT NULL,
            status TEXT NOT NULL,
            order_date TEXT NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers (customer_id)
        )
    """)

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS tickets_log (
            ticket_id INTEGER PRIMARY KEY AUTOINCREMENT,
            customer_id TEXT,
            action_taken TEXT,
            status TEXT,
            timestamp TEXT
        )
    """)

    today = datetime.now()
    customers = [
        ("CUST-101", "Aarav Sharma", "aarav@example.com", "Standard"),
        ("CUST-102", "Priya Nair", "priya@enterprise.io", "Enterprise"),
        ("CUST-103", "Rohan Verma", "rohan@example.com", "Pro"),
    ]

    orders = [
        ("ORD-5001", "CUST-101", "Basic Cloud Plan", 1500.0, "Delivered", (today - timedelta(days=3)).strftime("%Y-%m-%d")),
        ("ORD-5002", "CUST-102", "Enterprise API Pack", 12000.0, "Delivered", (today - timedelta(days=5)).strftime("%Y-%m-%d")),
        ("ORD-5003", "CUST-103", "Pro Analytics Addon", 2500.0, "Delivered", (today - timedelta(days=25)).strftime("%Y-%m-%d")),
    ]

    cursor.executemany("INSERT OR IGNORE INTO customers VALUES (?, ?, ?, ?)", customers)
    cursor.executemany("INSERT OR IGNORE INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders)

    conn.commit()
    conn.close()
    print("✅ Database initialized and seeded at:", DB_PATH)

if __name__ == "__main__":
    init_db()
