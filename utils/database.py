"""
database.py - Handles all SQLite database operations
=====================================================
This module creates and manages our database where we store:
  - Patient appointment records
  - Prediction results
  - Historical analytics

SQLite is a lightweight database that stores data in a single file —
perfect for learning and small projects!
"""

import sqlite3
import pandas as pd
import os

# Path to our database file (it will be created automatically)
DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'appointments.db')


def get_connection():
    """
    Creates and returns a connection to the SQLite database.
    Think of this like 'opening' the database file so we can read/write data.
    """
    # Ensure the data directory exists
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    return conn


def create_tables():
    """
    Creates the database tables if they don't already exist.
    A table is like a spreadsheet sheet — rows are records, columns are fields.
    """
    conn = get_connection()
    cursor = conn.cursor()  # A cursor lets us run SQL commands

    # SQL command to create our appointments table
    # Each column stores one piece of information about an appointment
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS appointments (
            id INTEGER PRIMARY KEY AUTOINCREMENT,  -- Unique ID for each record
            age INTEGER,                           -- Patient age
            gender TEXT,                           -- Male / Female
            waiting_days INTEGER,                  -- Days between scheduling and appointment
            sms_received INTEGER,                  -- Did they get an SMS reminder? (1=Yes, 0=No)
            previous_no_shows INTEGER,             -- How many times they missed before
            prediction TEXT,                       -- Our model's prediction: Show / No-Show
            probability REAL,                      -- Confidence of no-show (0.0 to 1.0)
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP  -- When this record was added
        )
    ''')

    conn.commit()   # Save changes
    conn.close()    # Close the connection (good practice!)
    print("✅ Database tables ready.")


def insert_prediction(age, gender, waiting_days, sms_received, previous_no_shows, prediction, probability):
    """
    Saves a new prediction record into the database.

    Parameters:
    -----------
    age               : int   - Patient's age
    gender            : str   - 'Male' or 'Female'
    waiting_days      : int   - Days waited for the appointment
    sms_received      : int   - 1 if SMS sent, 0 if not
    previous_no_shows : int   - Count of past missed appointments
    prediction        : str   - 'Show' or 'No-Show'
    probability       : float - Risk probability (0.0 to 1.0)
    """
    conn = get_connection()
    cursor = conn.cursor()

    # INSERT adds a new row into the table
    # The ? marks are placeholders — Python fills them in safely (prevents SQL injection!)
    cursor.execute('''
        INSERT INTO appointments
            (age, gender, waiting_days, sms_received, previous_no_shows, prediction, probability)
        VALUES (?, ?, ?, ?, ?, ?, ?)
    ''', (age, gender, waiting_days, sms_received, previous_no_shows, prediction, probability))

    conn.commit()
    conn.close()


def load_all_records():
    """
    Loads all appointment records from the database and returns them
    as a Pandas DataFrame (like a table you can work with in Python).
    """
    conn = get_connection()

    # pd.read_sql_query runs a SQL query and returns a DataFrame directly
    df = pd.read_sql_query("SELECT * FROM appointments ORDER BY created_at DESC", conn)
    conn.close()
    return df


def get_summary_stats():
    """
    Returns summary statistics for the analytics dashboard.
    This gives us totals, averages, and breakdowns.
    """
    conn = get_connection()
    cursor = conn.cursor()

    # Count total records
    cursor.execute("SELECT COUNT(*) FROM appointments")
    total = cursor.fetchone()[0]

    # Count how many were predicted as No-Show
    cursor.execute("SELECT COUNT(*) FROM appointments WHERE prediction = 'No-Show'")
    no_shows = cursor.fetchone()[0]

    # Count how many were predicted as Show
    cursor.execute("SELECT COUNT(*) FROM appointments WHERE prediction = 'Show'")
    shows = cursor.fetchone()[0]

    # Average risk probability across all records
    cursor.execute("SELECT AVG(probability) FROM appointments")
    avg_risk = cursor.fetchone()[0]

    conn.close()

    return {
        'total': total,
        'no_shows': no_shows,
        'shows': shows,
        'avg_risk': round(avg_risk * 100, 1) if avg_risk else 0
    }
