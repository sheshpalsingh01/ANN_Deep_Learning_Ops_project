"""Configure this checkout's DagsHub HTTPS remote from the project's .env."""

import os
from pathlib import Path

from dotenv import dotenv_values
from dvc.config import Config


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]
    token = dotenv_values(root / ".env").get("secret_access_key")
    if not token:
        raise SystemExit("Set secret_access_key to your DagsHub token in .env")

    os.umask(0o077)
    config = Config(root / ".dvc")
    with config.edit("local") as local:
        local["remote"].setdefault("dagshub", {})["password"] = token
