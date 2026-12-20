import sqlite3
from datetime import datetime
from langchain_core.tools import tool

DB_PATH = "support.db"

@tool
def lookup_customer_and_order(customer_id: str, order_id: str = "") -> str:
    """Fetches customer profile, VIP tier, and order details from the SQLite database."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("SELECT name, email, tier FROM customers WHERE customer_id = ?", (customer_id,))
    customer = cursor.fetchone()
    if not customer:
        conn.close()
        return f"No customer found with ID: {customer_id}"

    result = f"Customer: {customer[0]} | Email: {customer[1]} | Tier: {customer[2]}\n"

    if order_id:
        cursor.execute(
            "SELECT order_id, item_name, amount, status, order_date FROM orders WHERE order_id = ? AND customer_id = ?",
            (order_id, customer_id)
        )
        order = cursor.fetchone()
        if order:
            order_date = datetime.strptime(order[4], "%Y-%m-%d")
            days_old = (datetime.now() - order_date).days
            result += (
                f"Order ID: {order[0]} | Item: {order[1]} | Amount: ₹{order[2]} | "
                f"Status: {order[3]} | Order Date: {order[4]} ({days_old} days ago)"
            )
        else:
            result += f"Order {order_id} not found for this customer."
    else:
        cursor.execute("SELECT order_id, item_name, amount, status, order_date FROM orders WHERE customer_id = ?", (customer_id,))
        orders = cursor.fetchall()
        result += f"Recent Orders: {orders}"

    conn.close()
    return result

@tool
def execute_refund(customer_id: str, order_id: str, reason: str) -> str:
    """Marks an order as Refunded in SQLite and logs the action in tickets_log."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    cursor.execute("UPDATE orders SET status = 'Refunded' WHERE order_id = ?", (order_id,))
    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO tickets_log (customer_id, action_taken, status, timestamp) VALUES (?, ?, ?, ?)",
        (customer_id, f"Refund processed for {order_id}: {reason}", "Completed", timestamp)
    )

    conn.commit()
    conn.close()
    return f"✅ Refund successfully executed for Order {order_id} (Customer: {customer_id})."

@tool
def create_engineering_ticket(customer_id: str, summary: str, severity: str) -> str:
    """Logs a technical escalation ticket in tickets_log for the engineering team."""
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cursor.execute(
        "INSERT INTO tickets_log (customer_id, action_taken, status, timestamp) VALUES (?, ?, ?, ?)",
        (customer_id, f"[{severity}] Engineering Escalation: {summary}", "Escalated", timestamp)
    )

    conn.commit()
    conn.close()
    return f"🚨 Engineering escalation ticket created for {customer_id} with severity {severity}."

if __name__ == "__main__":
    print("--- Testing Database Lookup Tool ---")
    print(lookup_customer_and_order.invoke({"customer_id": "CUST-102", "order_id": "ORD-5002"}))
 