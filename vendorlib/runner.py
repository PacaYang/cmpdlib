"""Pipeline orchestration: content-keyed stage cache, progress in state.db, locking, publish.

Stage outputs live in work/stages/<stage>/<key>/ with a stage.json marker. The key hashes
the stage's parameters and its upstream keys, so a changed input (vendor file, filter.csv,
RDKit version, cutoff) reruns exactly the stages that depend on it.
"""

from __future__ import annotations

import fcntl
import json
import logging
import multiprocessing as mp
import os
import shutil
import signal
import traceback
from dataclasses import dataclass, field
from pathlib import Path

from .chem import RDKIT_VERSION, chem_signature
from .config import Config, file_digest, file_signature, stable_hash
from .state import StateDB, new_run_id, now

log = logging.getLogger(__name__)

ORDER = ["s1", "s2", "s3", "s4", "s5", "s6", "s7", "s8"]
DIRS = {"s1": "s1_ingest", "s2": "s2_dedup", "s3": "s3_fingerprints", "s4": "s4_neighbors",
        "s5": "s5_butina", "s6": "s6_collapse", "s7": "s7_props", "s8": "s8_export"}
RESUMABLE = {"s4"}
MARKER = "stage.json"


class Cancelled(BaseException):
    pass


class LockHeld(RuntimeError):
    pass


@dataclass
class StageContext:
    cfg: Config
    run_id: str
    stage: str
    key: str
    out: Path
    inputs: dict[str, Path]
    upstream_keys: dict[str, str]
    state_path: Path
    _state: StateDB | None = field(default=None, repr=False)

    def report(self, fraction: float, message: str | None = None) -> None:
        if self._state is None:
            self._state = StateDB(self.state_path)
        self._state.stage_progress(self.run_id, self.stage, min(max(fraction, 0.0), 1.0), message)

    def __getstate__(self):
        d = self.__dict__.copy()
        d["_state"] = None
        return d


def _stage_mod(stage: str):
    from .stages import (s1_ingest, s2_dedup, s3_fingerprints, s4_neighbors, s5_butina,
                         s6_collapse, s7_props, s8_export)
    return {"s1": s1_ingest, "s2": s2_dedup, "s3": s3_fingerprints, "s4": s4_neighbors,
            "s5": s5_butina, "s6": s6_collapse, "s7": s7_props, "s8": s8_export}[stage]


def _child_entry(ctx: StageContext, stage: str) -> None:
    """Entry point for a stage run in a spawned process (S4 on the GPU)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    signal.signal(signal.SIGTERM, signal.SIG_DFL)
    try:
        summary = _stage_mod(stage).run(ctx)
        (ctx.out / MARKER).write_text(json.dumps({"stage": ctx.stage, "key": ctx.key,
                                                  "finished_at": now(), "summary": summary}, default=str))
    except BaseException:
        (ctx.out / "error.txt").write_text(traceback.format_exc())
        raise


class Runner:
    def __init__(self, cfg: Config, run_id: str | None = None, force: set[str] | None = None,
                 until: str | None = None, subset: int | None = None, config_path: str | None = None):
        self.cfg = cfg
        self.run_id = run_id or new_run_id()
        self.force = set(force or ())
        self.until = until or "s8"
        if self.until not in ORDER:
            raise ValueError(f"--until must be one of {ORDER}")
        self.subset = subset
        self.config_path = config_path
        self.stages_root = cfg.work / "stages"
        self.keys: dict[str, str] = {}
        self.dirs: dict[str, Path] = {}
        self.summaries: dict[str, dict] = {}
        self.state: StateDB | None = None

    # ---- planning -------------------------------------------------------
    def _wants(self, stage: str) -> bool:
        return ORDER.index(stage) <= ORDER.index(self.until)

    def _forced(self, stage: str) -> bool:
        return "all" in self.force or stage.split(":")[0] in self.force or stage in self.force

    def plan(self) -> dict[str, str]:
        cfg, pp = self.cfg, self.cfg.pipeline
        salts = cfg.path(cfg.salts_file) if cfg.salts_file else None
        chem = chem_signature(salts)
        vendors = cfg.enabled_vendors()
        if not vendors:
            raise ValueError("no enabled vendors in config")
        self.vendor_files = {}
        for v in vendors:
            files = cfg.resolve_files(v)
            if not files:
                raise FileNotFoundError(f"{v.name}: no files match {v.files} under {cfg.data_root}")
            self.vendor_files[v.name] = files
            self.keys[f"s1:{v.name}"] = stable_hash({
                "stage": "s1", "v": _stage_mod("s1").VERSION, "chem": chem, "spec": v.ingest_params(),
                "files": [file_signature(f) for f in files], "subset": self.subset})
        k = self.keys
        k["s2"] = stable_hash({"stage": "s2", "v": _stage_mod("s2").VERSION,
                               "s1": [(v.name, k[f"s1:{v.name}"]) for v in vendors]})
        k["s3"] = stable_hash({"stage": "s3", "v": _stage_mod("s3").VERSION, "s2": k["s2"],
                               "radius": pp.fp_radius, "bits": pp.fp_bits, "rdkit": RDKIT_VERSION})
        frac = pp.cutoff_fraction()
        k["s4"] = stable_hash({"stage": "s4", "v": _stage_mod("s4").VERSION, "s3": k["s3"],
                               "cutoff": [frac.numerator, frac.denominator], "rows": pp.row_block})
        k["s5"] = stable_hash({"stage": "s5", "v": _stage_mod("s5").VERSION, "s4": k["s4"]})
        k["s6"] = stable_hash({"stage": "s6", "v": _stage_mod("s6").VERSION, "s5": k["s5"]})
        k["s7"] = stable_hash({"stage": "s7", "v": _stage_mod("s7").VERSION, "s2": k["s2"],
                               "filters": file_digest(cfg.path(cfg.filters_csv)), "rdkit": RDKIT_VERSION})
        k["s8"] = stable_hash({"stage": "s8", "v": _stage_mod("s8").VERSION, "s6": k["s6"],
                               "s7": k["s7"], "cutoff": pp.similarity_cutoff})
        for name, key in k.items():
            self.dirs[name] = self.stages_root / DIRS[name.split(":")[0]] / key
        return dict(k)

    # ---- execution ------------------------------------------------------
    def _ctx(self, stage: str, out: Path, inputs: list[str]) -> StageContext:
        return StageContext(cfg=self.cfg, run_id=self.run_id, stage=stage, key=self.keys[stage], out=out,
                            inputs={i: self.dirs[i] for i in inputs},
                            upstream_keys={i: self.keys[i] for i in self.keys}, state_path=self.cfg.state_db)

    def _cached(self, stage: str) -> dict | None:
        marker = self.dirs[stage] / MARKER
        if marker.exists() and not self._forced(stage):
            return json.loads(marker.read_text())["summary"]
        return None

    def _prepare(self, stage: str) -> Path:
        final = self.dirs[stage]
        partial = final.with_name(final.name + ".partial")
        if partial.exists() and stage.split(":")[0] not in RESUMABLE:
            shutil.rmtree(partial)
        partial.mkdir(parents=True, exist_ok=True)
        self.state.stage_start(self.run_id, stage, self.keys[stage])
        log.info("stage %s (key %s) started", stage, self.keys[stage])
        return partial

    def _commit(self, stage: str, partial: Path, summary: dict) -> None:
        final = self.dirs[stage]
        if not (partial / MARKER).exists():
            (partial / MARKER).write_text(json.dumps({"stage": stage, "key": self.keys[stage],
                                                      "finished_at": now(), "summary": summary}, default=str))
        if final.exists():  # forced rerun replaces the old cache entry
            old = final.with_name(final.name + ".old")
            if old.exists():
                shutil.rmtree(old)
            os.rename(final, old)
            shutil.rmtree(old)
        os.rename(partial, final)
        self.summaries[stage] = summary
        self.state.stage_finish(self.run_id, stage, "done", summary)
        log.info("stage %s done: %s", stage, json.dumps(summary, default=str)[:500])

    def _run_inline(self, stage: str, inputs: list[str], *args, **kwargs) -> dict:
        cached = self._cached(stage)
        if cached is not None:
            self.state.stage_start(self.run_id, stage, self.keys[stage], status="cached")
            self.summaries[stage] = cached
            log.info("stage %s cached (key %s)", stage, self.keys[stage])
            return cached
        partial = self._prepare(stage)
        try:
            summary = _stage_mod(stage.split(":")[0]).run(self._ctx(stage, partial, inputs), *args, **kwargs)
        except BaseException as e:
            self.state.stage_finish(self.run_id, stage,
                                    "cancelled" if isinstance(e, (Cancelled, KeyboardInterrupt)) else "failed",
                                    message=str(e)[:1000])
            raise
        self._commit(stage, partial, summary)
        return summary

    def _start_child(self, stage: str, inputs: list[str]):
        """Start a stage in a spawned process; returns (process, partial) or None if cached."""
        cached = self._cached(stage)
        if cached is not None:
            self.state.stage_start(self.run_id, stage, self.keys[stage], status="cached")
            self.summaries[stage] = cached
            return None
        partial = self._prepare(stage)
        (partial / MARKER).unlink(missing_ok=True)
        (partial / "error.txt").unlink(missing_ok=True)
        proc = mp.get_context("spawn").Process(target=_child_entry, args=(self._ctx(stage, partial, inputs), stage),
                                               name=f"vendorlib-{stage}")
        proc.start()
        return proc, partial

    def _join_child(self, stage: str, handle) -> None:
        if handle is None:
            return
        proc, partial = handle
        proc.join()
        if proc.exitcode != 0 or not (partial / MARKER).exists():
            err = (partial / "error.txt").read_text() if (partial / "error.txt").exists() else ""
            msg = err.strip().splitlines()[-1] if err.strip() else f"exit code {proc.exitcode}"
            self.state.stage_finish(self.run_id, stage, "failed", message=msg[:1000])
            raise RuntimeError(f"stage {stage} failed: {msg}\n{err}")
        summary = json.loads((partial / MARKER).read_text())["summary"]
        self._commit(stage, partial, summary)

    def _lock(self):
        self.cfg.work.mkdir(parents=True, exist_ok=True)
        fh = open(self.cfg.work / ".lock", "w")
        try:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            fh.close()
            raise LockHeld("another pipeline run is active (work/.lock is held)") from None
        return fh

    def run(self) -> dict:
        lock = self._lock()
        self.state = StateDB(self.cfg.state_db)
        options = {"force": sorted(self.force), "until": self.until, "subset": self.subset}
        if self.state.get_run(self.run_id) is None:
            self.state.create_run(self.run_id, options, self.cfg.model_dump(mode="json"))
        self.state.update_run(self.run_id, status="running", pid=os.getpid(), started_at=now(),
                              options=json.dumps(options))

        def _sigterm(*_):
            raise Cancelled("cancelled by SIGTERM")
        prev = signal.signal(signal.SIGTERM, _sigterm)
        child = None
        try:
            self.plan()
            vendors = [v for v in self.cfg.enabled_vendors()]
            for v in vendors:
                self._run_inline(f"s1:{v.name}", [], v, self.vendor_files[v.name], self.subset)
            s1_names = [f"s1:{v.name}" for v in vendors]
            if self._wants("s2"):
                self._run_inline("s2", s1_names, [v.name for v in vendors])
            if self._wants("s3"):
                self._run_inline("s3", ["s2"])
            if self._wants("s4"):
                child = self._start_child("s4", ["s3"])
                if self._wants("s7"):  # CPU stage overlaps the GPU stage
                    workers = max(1, self.cfg.pipeline.workers - 1)
                    self._run_inline("s7", ["s2"], workers=workers)
                self._join_child("s4", child)
                child = None
            if self._wants("s5"):
                self._run_inline("s5", ["s3", "s4"])
            if self._wants("s6"):
                self._run_inline("s6", ["s2", "s3", "s5"])
            if self._wants("s7") and "s7" not in self.summaries:
                self._run_inline("s7", ["s2"])
            output_db = None
            if self._wants("s8"):
                files = {v.name: [os.path.relpath(f, self.cfg.data_root) for f in self.vendor_files[v.name]]
                         for v in vendors}
                self._run_inline("s8", ["s2", "s3", "s6", "s7"], self._all_summaries(), files)
                output_db = str(self.publish())
            self.state.update_run(self.run_id, status="done", finished_at=now(), output_db=output_db)
            return {"run_id": self.run_id, "output_db": output_db, "keys": self.keys}
        except BaseException as e:
            if child is not None and child[0].is_alive():
                child[0].terminate()
                child[0].join(30)
            status = "cancelled" if isinstance(e, (Cancelled, KeyboardInterrupt)) else "failed"
            self.state.update_run(self.run_id, status=status, finished_at=now(), error=str(e)[:2000])
            raise
        finally:
            signal.signal(signal.SIGTERM, prev)
            self.state.close()
            lock.close()

    def _all_summaries(self) -> dict:
        out = {}
        for stage in self.keys:
            marker = self.dirs[stage] / MARKER
            if marker.exists():
                out[stage] = json.loads(marker.read_text())["summary"]
        return out

    def publish(self) -> Path:
        """Point output/library.db (or output/subset/ for --subset runs) at the new build."""
        out_dir = self.cfg.output / ("subset" if self.subset else "")
        out_dir.mkdir(parents=True, exist_ok=True)
        build = self.dirs["s8"]
        for name in ("library.db", "fingerprints.npy"):
            link = out_dir / name
            tmp = out_dir / f".{name}.tmp-{os.getpid()}"
            if tmp.is_symlink() or tmp.exists():
                tmp.unlink()
            os.symlink(os.path.relpath(build / name, out_dir), tmp)
            os.replace(tmp, link)
        log.info("published %s", out_dir / "library.db")
        return out_dir / "library.db"
