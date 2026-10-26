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
    """Create the expenses table if it does not exist."""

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