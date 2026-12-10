"""Shared API state and dependencies (used by app.py and the routes_* modules)."""

from __future__ import annotations

import fcntl
import subprocess
import threading
from pathlib import Path

from fastapi import HTTPException, Query, Request
from pydantic import BaseModel, Field

from ..chem import Standardizer
from ..config import Config, VendorSpec, load_config, save_config
from ..db import Library
from ..state import StateDB


class AppState:
    def __init__(self, config_path: Path):
        self.config_path = config_path
        self.children: dict[str, subprocess.Popen] = {}
        # slot ("full" | "subset") -> [current, previous] handles; the previous one stays open so a
        # request that started just before a new build was published can finish.
        self.slots: dict[str, list[Library]] = {}
        self.lock = threading.Lock()
        self.config_lock = threading.Lock()   # serializes read-modify-write of vendors.yaml
        self.count_slots = threading.BoundedSemaphore(2)
        self.receiving: set[tuple[str, str]] = set()  # (upload_id, file) being PUT right now
        self._std: Standardizer | None = None

    def config(self) -> Config:
        return load_config(self.config_path)

    def state(self) -> StateDB:
        return StateDB(self.config().state_db)

    def reap(self) -> None:
        """Wait on finished child processes so their PIDs don't linger as zombies."""
        for key, proc in list(self.children.items()):
            if proc.poll() is not None:
                del self.children[key]

    def library(self, subset: bool = False) -> Library:
        cfg = self.config()
        link = cfg.output / ("subset" if subset else "") / "library.db"
        if not link.exists():
            raise HTTPException(404, "no library has been built yet" + (" (subset)" if subset else ""))
        target = link.resolve()
        with self.lock:
            libs = self.slots.setdefault("subset" if subset else "full", [])
            for lib in libs:
                if lib.path == target:
                    return lib
            lib = Library(target)
            libs.insert(0, lib)
            for old in libs[2:]:
                old.close()
            del libs[2:]
            return lib

    def library_at(self, path: str) -> tuple[Library, bool]:
        """Handle for a specific build file (a SMARTS job's); (library, caller_must_close)."""
        with self.lock:
            for libs in self.slots.values():
                for lib in libs:
                    if str(lib.path) == path:
                        return lib, False
        if not Path(path).exists():
            raise HTTPException(410, "the library build this result came from no longer exists; run the scan again")
        return Library(path), True

    def standardizer(self) -> Standardizer:
        if self._std is None:
            cfg = self.config()
            self._std = Standardizer(cfg.path(cfg.salts_file) if cfg.salts_file else None)
        return self._std


def get_state(request: Request) -> AppState:
    return request.app.state.vendorlib


def lock_held(cfg: Config) -> bool:
    cfg.work.mkdir(parents=True, exist_ok=True)
    with open(cfg.work / ".lock", "w") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(fh, fcntl.LOCK_UN)
    return False


def custom_flags(lib: Library) -> list[str]:
    return [n for n, k in lib.flag_defs.items() if k == "smarts"]


def csv_list(value: str | None) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()] if value else []


def molecule_filters(vendors: str | None = Query(None, description="comma-separated vendor names"),
                     vendor_mode: str = Query("any", pattern="^(any|all|only)$"),
                     mw_min: float | None = None, mw_max: float | None = None,
                     logp_min: float | None = None, logp_max: float | None = None,
                     exclude: str | None = Query(None, description="comma-separated flags that must be 0/absent"),
                     require: str | None = Query(None, description="comma-separated flags that must be present"),
                     centroids_only: bool = False, cluster_id: int | None = None) -> dict:
    """Query-string filter shared by /molecules, /molecules/count and /molecules/export.csv."""
    return {"vendors": csv_list(vendors), "vendor_mode": vendor_mode, "mw_min": mw_min, "mw_max": mw_max,
            "logp_min": logp_min, "logp_max": logp_max, "exclude": csv_list(exclude),
            "require": csv_list(require), "centroids_only": centroids_only, "cluster_id": cluster_id}


class FilterBody(BaseModel):
    """The same filter as a JSON body (for POST /queries)."""
    vendors: list[str] = []
    vendor_mode: str = Field("any", pattern="^(any|all|only)$")
    mw_min: float | None = None
    mw_max: float | None = None
    logp_min: float | None = None
    logp_max: float | None = None
    exclude: list[str] = []
    require: list[str] = []
    centroids_only: bool = False
    cluster_id: int | None = None


def check_filters(lib: Library, filters: dict) -> None:
    """400 for unknown vendors or flags (Library.where raises KeyError/ValueError)."""
    try:
        lib.where(**filters)
    except (KeyError, ValueError) as e:
        raise HTTPException(400, e.args[0] if e.args else str(e))


def save_vendors(s: AppState, cfg: Config, vendors: list[VendorSpec]) -> Config:
    """Validate and write a new vendor list. Callers hold s.config_lock around read-modify-write."""
    for v in vendors:
        for pattern in v.files:
            try:
                cfg.check_under_data_root(pattern)
            except ValueError as e:
                raise HTTPException(400, str(e))
    try:
        new = Config.model_validate({**cfg.model_dump(mode="json"),
                                     "vendors": [v.model_dump(mode="json") for v in vendors]})
    except ValueError as e:
        raise HTTPException(422, str(e))
    save_config(new, s.config_path)
    return new
