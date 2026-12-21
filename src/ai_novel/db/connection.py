import os
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path


class DBManager:
    _local = threading.local()
    _lock = threading.Lock()

    @classmethod
    def get(cls, db_path: Path | str) -> sqlite3.Connection:
        # 规范化路径为绝对路径，防止不同工作目录下的相对路径解析到不同位置
        key = str(Path(db_path).resolve())
        # 每个线程拥有独立的连接；check_same_thread=False 是安全的，因为
        # thread-local 已经确保每个线程使用自己的连接对象
        if not hasattr(cls._local, "conns"):
            cls._local.conns = {}

        cached = cls._local.conns.get(key)
        try:
            st = os.stat(key)
            stat_id = (st.st_dev, st.st_ino)
        except FileNotFoundError:
            stat_id = None

        if cached is not None:
            conn, cached_dev, cached_ino = cached
            if stat_id is not None and (cached_dev, cached_ino) == stat_id:
                return conn
            # File was unlinked or replaced by a new inode: drop the stale connection.
            try:
                conn.close()
            except Exception:
                pass
            del cls._local.conns[key]

        conn = sqlite3.connect(key, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA busy_timeout = 5000")
        try:
            st = os.stat(key)
            dev, ino = st.st_dev, st.st_ino
        except FileNotFoundError:
            dev, ino = -1, -1
        cls._local.conns[key] = (conn, dev, ino)
        return conn

    @classmethod
    @contextmanager
    def transaction(cls, db_path: Path | str):
        conn = cls.get(db_path)
        try:
            conn.execute("BEGIN IMMEDIATE")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise

    @classmethod
    def close_all(cls):
        # Close thread-local connections
        if hasattr(cls._local, "conns"):
            for entry in cls._local.conns.values():
                conn = entry[0] if isinstance(entry, tuple) else entry
                conn.close()
            cls._local.conns.clear()
        from ai_novel.db.schema import clear_init_cache
        clear_init_cache()
