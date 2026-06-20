import os
import sqlite3
import hashlib
import uuid

# Define DB path
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)
DB_PATH = os.path.join(PROJECT_DIR, "data", "veridex.db")

def get_connection():
    """Returns a connection to the SQLite database."""
    # Ensure data directory exists
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initializes the database schema if tables do not exist."""
    conn = get_connection()
    cursor = conn.cursor()
    
    # Create users table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            salt TEXT NOT NULL
        )
    """)
    
    # Create history table
    cursor.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            text TEXT NOT NULL,
            verdict TEXT NOT NULL,
            confidence REAL NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
    """)
    
    conn.commit()
    conn.close()

def hash_password(password: str, salt: str) -> str:
    """Generates a SHA-256 hash for a password using a salt."""
    return hashlib.sha256((password + salt).encode('utf-8')).hexdigest()

def register_user(username: str, password: str) -> bool:
    """
    Registers a new user in the database.
    Returns:
        bool: True if registration was successful, False if username is already taken.
    """
    username = username.strip()
    password = password.strip()
    if not username or not password:
        raise ValueError("Username and password cannot be empty.")
        
    conn = get_connection()
    cursor = conn.cursor()
    
    # Check if username exists (case-insensitive check by matching lower-case)
    cursor.execute("SELECT id FROM users WHERE LOWER(username) = LOWER(?)", (username,))
    if cursor.fetchone():
        conn.close()
        return False
        
    salt = uuid.uuid4().hex
    pwd_hash = hash_password(password, salt)
    
    try:
        cursor.execute(
            "INSERT INTO users (username, password_hash, salt) VALUES (?, ?, ?)",
            (username, pwd_hash, salt)
        )
        conn.commit()
        success = True
    except sqlite3.IntegrityError:
        success = False
    finally:
        conn.close()
        
    return success

def verify_user(username: str, password: str) -> dict or None:
    """
    Verifies user credentials.
    Returns:
        dict: User data (id, username) if valid, None otherwise.
    """
    username = username.strip()
    password = password.strip()
    if not username or not password:
        return None
        
    conn = get_connection()
    cursor = conn.cursor()
    
    # Match user case-insensitively for username but query actual user row
    cursor.execute("SELECT id, username, password_hash, salt FROM users WHERE LOWER(username) = LOWER(?)", (username,))
    row = cursor.fetchone()
    conn.close()
    
    if not row:
        return None
        
    stored_hash = row["password_hash"]
    salt = row["salt"]
    
    if hash_password(password, salt) == stored_hash:
        return {
            "id": row["id"],
            "username": row["username"]
        }
    return None

def save_history(user_id: int, title: str, text: str, verdict: str, confidence: float):
    """Saves an analysis record to the user's history in the database."""
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute(
        "INSERT INTO history (user_id, title, text, verdict, confidence) VALUES (?, ?, ?, ?, ?)",
        (user_id, title.strip(), text.strip(), verdict, confidence)
    )
    conn.commit()
    conn.close()

def get_history(user_id: int, limit: int = 30) -> list:
    """
    Retrieves the analysis history for a user, sorted by timestamp descending.
    Returns list of dicts.
    """
    conn = get_connection()
    cursor = conn.cursor()
    
    cursor.execute(
        "SELECT id, title, text, verdict, confidence, timestamp FROM history WHERE user_id = ? ORDER BY timestamp DESC, id DESC LIMIT ?",
        (user_id, limit)
    )
    rows = cursor.fetchall()
    conn.close()
    
    history_list = []
    for row in rows:
        history_list.append({
            "id": row["id"],
            "title": row["title"],
            "text": row["text"],
            "verdict": row["verdict"],
            "confidence": row["confidence"],
            "timestamp": row["timestamp"]
        })
    return history_list

def clear_history(user_id: int):
    """Deletes all history records for a specific user."""
    conn = get_connection()
    cursor = conn.cursor()
    cursor.execute("DELETE FROM history WHERE user_id = ?", (user_id,))
    conn.commit()
    conn.close()
