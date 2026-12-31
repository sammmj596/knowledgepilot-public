"""The database password has no built-in default; it must come from the environment."""
import os
import subprocess
import sys
import unittest
from pathlib import Path

BACKEND = Path(__file__).resolve().parent.parent


class ConfigDefaultsTests(unittest.TestCase):
    def test_mysql_password_has_no_hard_coded_default(self):
        env = {k: v for k, v in os.environ.items() if k != "MYSQL_PASSWORD"}
        code = ("import dotenv; dotenv.load_dotenv = lambda *a, **k: None\n"
                "from app import config\n"
                "print(repr(config.MYSQL_PASSWORD))")
        out = subprocess.run([sys.executable, "-c", code], cwd=BACKEND, env=env,
                             capture_output=True, text=True, check=True).stdout.strip()
        self.assertEqual(out, "''")


if __name__ == "__main__":
    unittest.main()
