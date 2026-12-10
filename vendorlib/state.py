"""Run/stage bookkeeping in work/state.db (SQLite, WAL) so the CLI and API share one view."""

from __future__ import annotations

import json
import os
import sqlite3
import time
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    status TEXT NOT NULL,            -- queued | running | done | failed | cancelled
    pid INTEGER,
    created_at TEXT, started_at TEXT, finished_at TEXT,
    options TEXT, config_snapshot TEXT,
    output_db TEXT, error TEXT, log_path TEXT
);
CREATE TABLE IF NOT EXISTS run_stages (
    run_id TEXT NOT NULL,
    stage TEXT NOT NULL,
    key TEXT,
    status TEXT NOT NULL,            -- running | cached | done | failed | cancelled
    progress REAL DEFAULT 0,
    message TEXT,
    summary TEXT,
    started_at TEXT, finished_at TEXT,
    PRIMARY KEY (run_id, stage)
);
CREATE TABLE IF NOT EXISTS jobs (
    job_id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,              -- smarts | upload
    status TEXT NOT NULL,            -- queued | running | done | failed | cancelled
    pid INTEGER,
    created_at TEXT, started_at TEXT, finished_at TEXT,
    params TEXT, progress REAL DEFAULT 0, message TEXT,
    result TEXT, error TEXT, log_path TEXT
);
"""

ACTIVE = ("queued", "running")
ACTIVE_SQL_RUNS = "SELECT run_id, pid, status, created_at FROM runs WHERE status IN (?,?)"
ACTIVE_SQL_JOBS = "SELECT job_id, pid, status, created_at FROM jobs WHERE status IN (?,?)"


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_run_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S-") + os.urandom(2).hex()


def pid_alive(pid: int | None) -> bool:
    if not pid:
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class StateDB:
    def __init__(self, path: Path | str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), timeout=60, isolation_level=None)
        self.conn.row_factory = sqlite3.Row
        self._enable_wal()
        self.conn.executescript(SCHEMA)
        self._last_progress: dict[str, float] = {}

    def _enable_wal(self) -> None:
        """Switch to WAL once. WAL persists in the file, so later opens only read the mode; the
        switch itself needs an exclusive lock and SQLite's busy timeout doesn't cover it, so
        concurrent first opens (or an open during a write) get "database is locked" at once."""
        delay = 0.01
        for _ in range(60):
            try:
                if self.conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
                    return
                self.conn.execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) and "busy" not in str(e):
                    raise
                time.sleep(delay)
                delay = min(delay * 2, 0.5)
        self.conn.execute("PRAGMA journal_mode=WAL")  # let the final error surface

    def close(self):
        self.conn.close()

    # ---- runs -----------------------------------------------------------
    def create_run(self, run_id: str, options: dict, config_snapshot: dict,
                   log_path: str | None = None, status: str = "queued") -> None:
        self.conn.execute(
            "INSERT INTO runs(run_id, status, created_at, options, config_snapshot, log_path)"
            " VALUES (?,?,?,?,?,?)",
            (run_id, status, now(), json.dumps(options), json.dumps(config_snapshot), log_path))

    def update_run(self, run_id: str, **fields) -> None:
        if not fields:
            return
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.conn.execute(f"UPDATE runs SET {cols} WHERE run_id = ?", (*fields.values(), run_id))

    def get_run(self, run_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            return None
        run = _decode_run(dict(row))
        run["stages"] = [_decode_stage(dict(r)) for r in self.conn.execute(
            "SELECT * FROM run_stages WHERE run_id = ? ORDER BY started_at, stage", (run_id,))]
        return run

    def list_runs(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute(
            "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
        return [_decode_run(dict(r)) for r in rows]

    def active_runs(self) -> list[dict]:
        self.reap_dead()
        rows = self.conn.execute(
            f"SELECT * FROM runs WHERE status IN ({','.join('?' * len(ACTIVE))})", ACTIVE)
        return [_decode_run(dict(r)) for r in rows]

    def reap_dead(self, grace_s: float = 30.0) -> None:
        """Mark runs and jobs whose process is gone as failed (crash, OOM kill, reboot)."""
        for r in self._dead(ACTIVE_SQL_RUNS, grace_s):
            self.update_run(r["run_id"], status="failed", finished_at=now(),
                            error="pipeline process exited unexpectedly")
            self.conn.execute(
                "UPDATE run_stages SET status='failed', finished_at=? WHERE run_id=? AND status='running'",
                (now(), r["run_id"]))
        for r in self._dead(ACTIVE_SQL_JOBS, grace_s):
            self.update_job(r["job_id"], status="failed", finished_at=now(),
                            error="job process exited unexpectedly")

    def _dead(self, sql: str, grace_s: float) -> list[sqlite3.Row]:
        out = []
        for r in self.conn.execute(sql, ACTIVE).fetchall():
            if r["status"] == "queued" and r["pid"] is None:
                created = datetime.fromisoformat(r["created_at"]).timestamp()
                if time.time() - created < grace_s:
                    continue
            elif pid_alive(r["pid"]):
                continue
            out.append(r)
        return out

    # ---- jobs (SMARTS scans, upload processing) -------------------------
    def create_job(self, job_id: str, kind: str, params: dict, log_path: str | None = None) -> None:
        self.conn.execute(
            "INSERT INTO jobs(job_id, kind, status, created_at, params, log_path) VALUES (?,?,?,?,?,?)",
            (job_id, kind, "queued", now(), json.dumps(params), log_path))

    def update_job(self, job_id: str, **fields) -> None:
        if not fields:
            return
        for k in ("params", "result"):
            if k in fields and not isinstance(fields[k], str) and fields[k] is not None:
                fields[k] = json.dumps(fields[k], default=str)
        cols = ", ".join(f"{k} = ?" for k in fields)
        self.conn.execute(f"UPDATE jobs SET {cols} WHERE job_id = ?", (*fields.values(), job_id))

    def job_progress(self, job_id: str, progress: float, message: str | None = None,
                     min_interval: float = 1.0) -> None:
        t = time.monotonic()
        key = f"job:{job_id}"
        if t - self._last_progress.get(key, 0.0) < min_interval and progress < 1.0:
            return
        self._last_progress[key] = t
        self.conn.execute("UPDATE jobs SET progress = ?, message = COALESCE(?, message) WHERE job_id = ?",
                          (float(progress), message, job_id))

    def get_job(self, job_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM jobs WHERE job_id = ?", (job_id,)).fetchone()
        return _decode_job(dict(row)) if row is not None else None

    def list_jobs(self, kind: str | None = None, limit: int = 50) -> list[dict]:
        sql, args = "SELECT * FROM jobs", []
        if kind:
            sql, args = sql + " WHERE kind = ?", [kind]
        rows = self.conn.execute(sql + " ORDER BY created_at DESC LIMIT ?", (*args, limit)).fetchall()
        return [_decode_job(dict(r)) for r in rows]

    def last_stage_durations(self, subset: bool = False) -> dict[str, float]:
        """Seconds each stage took in its most recent successful full (or subset) build."""
        rows = self.conn.execute(
            "SELECT rs.stage, rs.started_at, rs.finished_at FROM run_stages rs JOIN runs r USING (run_id)"
            " WHERE rs.status = 'done' AND rs.finished_at IS NOT NULL"
            " AND (json_extract(r.options, '$.subset') IS NOT NULL) = ? ORDER BY rs.finished_at DESC",
            (int(subset),))
        out: dict[str, float] = {}
        for r in rows:
            if r["stage"] not in out:
                out[r["stage"]] = (datetime.fromisoformat(r["finished_at"])
                                   - datetime.fromisoformat(r["started_at"])).total_seconds()
        return out

    # ---- stages ---------------------------------------------------------
    def stage_start(self, run_id: str, stage: str, key: str, status: str = "running") -> None:
        self.conn.execute(
            "INSERT OR REPLACE INTO run_stages(run_id, stage, key, status, progress, started_at)"
            " VALUES (?,?,?,?,?,?)",
            (run_id, stage, key, status, 1.0 if status == "cached" else 0.0, now()))

    def stage_progress(self, run_id: str, stage: str, progress: float,
                       message: str | None = None, min_interval: float = 1.0) -> None:
        t = time.monotonic()
        if t - self._last_progress.get(stage, 0.0) < min_interval and progress < 1.0:
            return
        self._last_progress[stage] = t
        self.conn.execute(
            "UPDATE run_stages SET progress = ?, message = COALESCE(?, message)"
            " WHERE run_id = ? AND stage = ?", (float(progress), message, run_id, stage))

    def stage_finish(self, run_id: str, stage: str, status: str,
                     summary: dict | None = None, message: str | None = None) -> None:
        self.conn.execute(
            "UPDATE run_stages SET status = ?, progress = CASE WHEN ? = 'done' THEN 1.0 ELSE progress END,"
            " summary = COALESCE(?, summary), message = COALESCE(?, message), finished_at = ?"
            " WHERE run_id = ? AND stage = ?",
            (status, status, json.dumps(summary, default=str) if summary is not None else None,
             message, now(), run_id, stage))


def _decode_run(d: dict) -> dict:
    for k in ("options", "config_snapshot"):
        if d.get(k):
            d[k] = json.loads(d[k])
    return d


def _decode_stage(d: dict) -> dict:
    if d.get("summary"):
        d["summary"] = json.loads(d["summary"])
    return d


def _decode_job(d: dict) -> dict:
    for k in ("params", "result"):
        if d.get(k):
            d[k] = json.loads(d[k])
    return d


def is_vendorlib_process(pid: int | None) -> bool:
    """True if pid is alive and is a `python -m vendorlib ...` process (guards against PID reuse)."""
    if not pid_alive(pid):
        return False
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False
    return b"vendorlib" in cmdline
