# utils/db.py

import psycopg2
import yaml
from contextlib import contextmanager


def load_config():
    with open(r"/home/abdallahahmed/NexaMind/ai_generator/config/settings.yaml", "r") as f:
        return yaml.safe_load(f)


@contextmanager
def get_db_connection():
    config = load_config()["database"]

    conn = psycopg2.connect(
        host=config["host"],
        port=config["port"],
        database=config["name"],
        user=config["user"],
        password=config["password"]
    )

    try:
        yield conn
        conn.commit()
    except Exception as e:
        conn.rollback()
        raise e
    finally:
        conn.close()
