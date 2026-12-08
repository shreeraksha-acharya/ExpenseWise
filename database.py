import sqlite3
import os

# Database configuration
DATABASE_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "expensewise.db"
)


def get_connection():
    """Create and return a database connection."""
    connection = sqlite3.connect(DATABASE_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def initialize_database():
    """Create expenses and budgets tables if they do not exist."""

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS expenses (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                merchant TEXT,
                expense_date TEXT,
                amount REAL NOT NULL,
                category TEXT DEFAULT 'Uncategorized',
                receipt_filename TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        # Monthly budget storage
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS budgets (
                month TEXT PRIMARY KEY,
                amount REAL NOT NULL
            )
        """)
                # User accounts for login and signup
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)

        connection.commit()

    finally:
        connection.close()


def add_expense(
    merchant,
    expense_date,
    amount,
    category="Uncategorized",
    receipt_filename=None
):
    """Save an expense and return its database ID."""

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO expenses (
                merchant,
                expense_date,
                amount,
                category,
                receipt_filename
            )
            VALUES (?, ?, ?, ?, ?)
        """, (
            merchant,
            expense_date,
            amount,
            category,
            receipt_filename
        ))

        connection.commit()

        return cursor.lastrowid

    finally:
        connection.close()


def get_all_expenses():
    """Retrieve all saved expenses."""

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT *
            FROM expenses
            ORDER BY id DESC
        """)

        return [
            dict(row)
            for row in cursor.fetchall()
        ]

    finally:
        connection.close()


def update_expense(
    expense_id,
    merchant,
    expense_date,
    amount,
    category
):
    """Update an existing expense and return whether it was found."""

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            UPDATE expenses
            SET merchant = ?,
                expense_date = ?,
                amount = ?,
                category = ?
            WHERE id = ?
        """, (
            merchant,
            expense_date,
            amount,
            category,
            expense_id
        ))

        connection.commit()

        return cursor.rowcount > 0

    finally:
        connection.close()


def save_budget(month: str, amount: float):
    """Save or update a monthly budget."""

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO budgets (month, amount)
            VALUES (?, ?)
            ON CONFLICT(month)
            DO UPDATE SET amount = excluded.amount
        """, (month, amount))

        connection.commit()

        return {
            "month": month,
            "amount": amount
        }

    finally:
        connection.close()


def get_budget(month: str):
    """Retrieve a monthly budget."""

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute(
            "SELECT month, amount FROM budgets WHERE month = ?",
            (month,)
        )

        row = cursor.fetchone()

        if row is None:
            return None

        return {
            "month": row["month"],
            "amount": row["amount"]
        }
    finally:
        connection.close()


def create_user(name: str, email: str, password_hash: str):
    """Create a new user account."""

    

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            INSERT INTO users (name, email, password_hash)
            VALUES (?, ?, ?)
        """, (name, email, password_hash))

        connection.commit()
        return True

    except sqlite3.IntegrityError:
        return False

    finally:
        connection.close()


def get_user_by_email(email: str):
    """Find a user by email."""

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT * FROM users
            WHERE email = ?
        """, (email,))

        row = cursor.fetchone()

        return dict(row) if row else None

    finally:
        connection.close()
