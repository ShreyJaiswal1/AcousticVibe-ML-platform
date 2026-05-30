import os, pickle, threading
import numpy as np
from src.core.config import DB_FILE, DB_VERSION

VECTOR_DATABASE = {}
METADATA_DATABASE = {}
db_lock = threading.RLock()

def load_databases():
    global VECTOR_DATABASE, METADATA_DATABASE
    if os.path.exists(DB_FILE):
        try:
            with open(DB_FILE, "rb") as f:
                data = pickle.load(f)
            if data.get("version") == DB_VERSION:
                VECTOR_DATABASE.clear()
                VECTOR_DATABASE.update(data.get("vectors", {}))
                METADATA_DATABASE.clear()
                METADATA_DATABASE.update(data.get("metadata", {}))
                return
        except Exception:
            pass
    VECTOR_DATABASE.clear()
    METADATA_DATABASE.clear()

def save_databases():
    with db_lock:
        try:
            with open(DB_FILE, "wb") as f:
                pickle.dump({"version": DB_VERSION, "vectors": VECTOR_DATABASE, "metadata": METADATA_DATABASE}, f)
        except Exception:
            pass

load_databases()
