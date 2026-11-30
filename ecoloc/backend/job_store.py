"""Persist import jobs and external case references in the workspace."""

from contextlib import closing
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import sqlite3


_PROGRESS_BAR = re.compile(r"(?<!\d)\d{1,3}%\|")


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


class JobStore:
    def __init__(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "jobs.sqlite3"
        self._lease = (directory / "worker.lock").open("a+b")
        try:
            if os.name == "nt":
                import msvcrt

                msvcrt.locking(self._lease.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(self._lease, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self._lease.close()
            raise ValueError("此病例管理目录已由另一个流水线服务使用。") from exc
        try:
            with closing(self._connect()) as db, db:
                db.executescript("""
                    CREATE TABLE IF NOT EXISTS jobs (
                        id TEXT PRIMARY KEY,
                        state TEXT NOT NULL,
                        stage TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        error TEXT,
                        log_tail TEXT NOT NULL DEFAULT '',
                        result_manifest TEXT,
                        config TEXT NOT NULL
                    );
                    CREATE TABLE IF NOT EXISTS cases (
                        id TEXT PRIMARY KEY,
                        label TEXT NOT NULL,
                        manifest_path TEXT UNIQUE NOT NULL
                    );
                """)
        except BaseException:
            self.close()
            raise

    def _connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        return db

    def add_job(self, job_id, config):
        return self.add_jobs([(job_id, config)])[0]

    def add_jobs(self, jobs):
        now = timestamp()
        with closing(self._connect()) as db, db:
            return [dict(db.execute("""
                INSERT INTO jobs (id, state, stage, created_at, updated_at, config)
                VALUES (?, 'queued', 'preflight', ?, ?, ?) RETURNING *
                """, (job_id, now, now, json.dumps(config, ensure_ascii=False))).fetchone())
                    for job_id, config in jobs]

    def get_job(self, job_id):
        with closing(self._connect()) as db:
            result = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
        if result is None:
            raise ValueError("找不到指定的流水线任务。")
        return dict(result)

    def list_jobs(self):
        with closing(self._connect()) as db:
            return [dict(item) for item in db.execute("SELECT * FROM jobs ORDER BY rowid DESC")]

    def delete_job(self, job_id) -> bool:
        with closing(self._connect()) as db, db:
            cur = db.execute("DELETE FROM jobs WHERE id = ?", (job_id,))
            return cur.rowcount > 0

    def delete_jobs(self, job_ids) -> int:
        parameters = [(job_id,) for job_id in job_ids]
        if not parameters:
            return 0
        with closing(self._connect()) as db, db:
            cur = db.executemany("DELETE FROM jobs WHERE id = ?", parameters)
            return cur.rowcount

    def update(self, job_id, *, state=None, stage=None, error=None, result_manifest=None, log=None, registration=None,
               config=None):
        config_json = json.dumps(config, ensure_ascii=False) if config is not None else None
        with closing(self._connect()) as db, db:
            db.execute("""
                UPDATE jobs SET updated_at = ?, state = COALESCE(?, state), stage = COALESCE(?, stage),
                    error = COALESCE(?, error), result_manifest = COALESCE(?, result_manifest),
                    log_tail = substr(log_tail || ?, -12000), config = COALESCE(?, config)
                WHERE id = ?
                """, (timestamp(), state, stage, error, result_manifest, f"{log}\n" if log else "", config_json, job_id))
            if registration is not None:
                self._register(db, *registration)

    def append_command_log(self, job_id, log):
        with closing(self._connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT log_tail FROM jobs WHERE id = ?", (job_id,)).fetchone()
            if row is None:
                return
            tail = row["log_tail"].removesuffix("\n")
            lines = tail.split("\n") if tail else []
            trailing_progress = bool(lines and _PROGRESS_BAR.search(lines[-1]))
            for line in log.split("\n"):
                progress = bool(_PROGRESS_BAR.search(line))
                if progress and trailing_progress:
                    lines[-1] = line
                else:
                    lines.append(line)
                trailing_progress = progress
            db.execute("UPDATE jobs SET updated_at = ?, log_tail = substr(?, -12000) WHERE id = ?",
                       (timestamp(), "\n".join(lines) + "\n", job_id))

    @staticmethod
    def _register(db, case_id, label, manifest_path):
        db.execute("""
            INSERT INTO cases (id, label, manifest_path) VALUES (?, ?, ?)
            ON CONFLICT (id) DO UPDATE SET label = excluded.label
            """, (case_id, label, str(manifest_path)))

    def register(self, case_id, label, manifest_path):
        with closing(self._connect()) as db, db:
            self._register(db, case_id, label, manifest_path)
        return {"id": case_id, "label": label, "manifest_path": str(manifest_path)}

    def list_cases(self):
        with closing(self._connect()) as db:
            return [dict(item) for item in db.execute("SELECT * FROM cases ORDER BY rowid DESC")]

    def unregister(self, case_id) -> bool:
        with closing(self._connect()) as db, db:
            cur = db.execute("DELETE FROM cases WHERE id = ?", (case_id,))
            return cur.rowcount > 0

    def close(self):
        self._lease.close()
