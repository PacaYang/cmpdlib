"""Background jobs (SMARTS scans, upload processing) run as `python -m vendorlib job <id>`.

Same model as pipeline runs: the API only spawns a detached process and reads work/state.db;
the job process records its own progress and result there.
"""

from __future__ import annotations

import logging
import os
import re
import signal
import subprocess
import sys
import traceback
from pathlib import Path

from .config import PROJECT_ROOT, Config
from .state import StateDB, is_vendorlib_process, new_run_id, now

log = logging.getLogger(__name__)

ID_RE = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{4}$")  # job and upload ids (state.new_run_id format)


class JobCancelled(BaseException):
    """Raised by the SIGTERM handler; BaseException so `except Exception` blocks don't swallow it."""


def check_id(value: str) -> str:
    if not ID_RE.match(value or ""):
        raise ValueError(f"invalid id {value!r}")
    return value


def spawn_process(cmd: list[str], log_path: Path) -> subprocess.Popen:
    """Start a detached vendorlib process in its own session (so cancel can signal its group)."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "ab") as logf:
        return subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=logf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)


def cancel_process(pid: int | None) -> bool:
    """SIGTERM a vendorlib process and its group. Refuses PIDs that are not vendorlib processes,
    so a stale PID recycled by the OS is never signalled. Returns True if a signal was sent."""
    if not is_vendorlib_process(pid):
        return False
    try:
        os.killpg(pid, signal.SIGTERM)  # started with start_new_session: pid is the group id
    except (ProcessLookupError, PermissionError):
        try:
            os.kill(pid, signal.SIGTERM)  # e.g. a run started from the CLI, not a group leader
        except ProcessLookupError:
            return False
    return True


def start_job(cfg: Config, config_path: Path, state: StateDB, kind: str, params: dict,
              job_id: str | None = None) -> tuple[subprocess.Popen, dict]:
    job_id = job_id or new_run_id()
    log_path = cfg.work / "logs" / f"job-{job_id}.log"
    state.create_job(job_id, kind, params, str(log_path))
    cmd = [sys.executable, "-m", "vendorlib", "--config", str(config_path), "job", job_id]
    proc = spawn_process(cmd, log_path)
    state.update_job(job_id, pid=proc.pid)
    return proc, state.get_job(job_id)


def run_job(cfg: Config, config_path: Path, job_id: str) -> int:
    """CLI entry point: execute one queued job and record its outcome."""
    from . import query, uploads
    handlers = {"smarts": query.run_job, "upload": uploads.run_job}
    state = StateDB(cfg.state_db)
    job = state.get_job(check_id(job_id))
    if job is None:
        raise SystemExit(f"unknown job {job_id}")
    if job["kind"] not in handlers:
        raise SystemExit(f"unknown job kind {job['kind']!r}")
    state.update_job(job_id, status="running", pid=os.getpid(), started_at=now())

    def _sigterm(*_):
        raise JobCancelled("cancelled")
    prev = signal.signal(signal.SIGTERM, _sigterm)
    try:
        result = handlers[job["kind"]](cfg, Path(config_path), state, job_id, job["params"])
        state.update_job(job_id, status="done", finished_at=now(), progress=1.0, result=result)
        log.info("job %s done: %s", job_id, result)
        return 0
    except (JobCancelled, KeyboardInterrupt):
        state.update_job(job_id, status="cancelled", finished_at=now(), error="cancelled")
        log.info("job %s cancelled", job_id)
        return 1
    except Exception as e:
        traceback.print_exc()
        state.update_job(job_id, status="failed", finished_at=now(), error=str(e)[:2000])
        return 1
    finally:
        signal.signal(signal.SIGTERM, prev)
        state.close()
