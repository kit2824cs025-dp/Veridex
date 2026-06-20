import unittest
import os
import sys

# Append parent directory to system path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import src.database as db

class TestDatabase(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        # Override database path to use a test database
        cls.original_db_path = db.DB_PATH
        cls.test_db_path = os.path.join(os.path.dirname(cls.original_db_path), "test_veridex.db")
        db.DB_PATH = cls.test_db_path

    @classmethod
    def tearDownClass(cls):
        # Restore original database path and remove test database file
        db.DB_PATH = cls.original_db_path
        if os.path.exists(cls.test_db_path):
            try:
                os.remove(cls.test_db_path)
            except Exception as e:
                print(f"Could not remove test database file: {e}")

    def setUp(self):
        # Re-initialize database schema before each test
        if os.path.exists(self.test_db_path):
            try:
                os.remove(self.test_db_path)
            except Exception:
                pass
        db.init_db()

    def test_user_registration(self):
        # Normal registration
        success = db.register_user("testuser", "password123")
        self.assertTrue(success)
        
        # Duplicate registration (should fail case-insensitively)
        success_duplicate = db.register_user("TestUser", "password456")
        self.assertFalse(success_duplicate)

    def test_user_verification(self):
        db.register_user("authuser", "securepass")
        
        # Valid login
        user = db.verify_user("authuser", "securepass")
        self.assertIsNotNone(user)
        self.assertEqual(user["username"], "authuser")
        self.assertIn("id", user)
        
        # Case-insensitive login check
        user_caps = db.verify_user("AuthUser", "securepass")
        self.assertIsNotNone(user_caps)
        
        # Invalid password
        user_bad_pwd = db.verify_user("authuser", "wrongpass")
        self.assertIsNone(user_bad_pwd)
        
        # Non-existent user
        user_missing = db.verify_user("nonexistent", "somepass")
        self.assertIsNone(user_missing)

    def test_user_history(self):
        db.register_user("historyuser", "pass1")
        user = db.verify_user("historyuser", "pass1")
        user_id = user["id"]
        
        # Initially empty history
        hist = db.get_history(user_id)
        self.assertEqual(len(hist), 0)
        
        # Save history item
        db.save_history(
            user_id=user_id,
            title="Conspiracy Theory exposed!",
            text="This is text containing warning leak conspiracy about secret cabals.",
            verdict="Fake",
            confidence=89.5
        )
        
        # Retrieve history item
        hist = db.get_history(user_id)
        self.assertEqual(len(hist), 1)
        self.assertEqual(hist[0]["title"], "Conspiracy Theory exposed!")
        self.assertEqual(hist[0]["verdict"], "Fake")
        self.assertEqual(hist[0]["confidence"], 89.5)
        
        # Save another history item
        db.save_history(
            user_id=user_id,
            title="Standard news item",
            text="The Senate passed the legislative package today.",
            verdict="Real",
            confidence=95.0
        )
        
        # Check sorting (should be descending, newest first)
        hist2 = db.get_history(user_id)
        self.assertEqual(len(hist2), 2)
        self.assertEqual(hist2[0]["title"], "Standard news item")
        self.assertEqual(hist2[1]["title"], "Conspiracy Theory exposed!")
        
        # Clear history
        db.clear_history(user_id)
        hist_cleared = db.get_history(user_id)
        self.assertEqual(len(hist_cleared), 0)

if __name__ == "__main__":
    unittest.main()
