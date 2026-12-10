"""Ad-hoc SMARTS scan over a library build (background job).

The SQL filters (MW, logP, flags, vendors) narrow the candidates first; workers then run
HasSubstructMatch on each candidate, the same test S7 uses for the filter.csv flags.
Results are sorted id arrays in work/jobs/<job_id>/, tied to the library file that was scanned.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import numpy as np
from rdkit import Chem

from .chem import compile_smarts
from .config import Config
from .db import Library
from .parallel import parallel_map
from .state import StateDB

CHUNK = 20_000
MAX_PATTERNS = 10
MAX_PATTERN_CHARS = 1000
KEEP_JOBS = 10

_PATTERNS: list[tuple[Chem.Mol, bool]] = []  # worker-side: (pattern, must_match)


def validate_patterns(smarts: list[dict]) -> list[dict]:
    """[{pattern, mode: exclude|require}] -> cleaned list; ValueError on bad input."""
    if not smarts:
        raise ValueError("at least one SMARTS pattern is required")
    if len(smarts) > MAX_PATTERNS:
        raise ValueError(f"at most {MAX_PATTERNS} SMARTS patterns")
    out = []
    for item in smarts:
        pattern, mode = (item.get("pattern") or "").strip(), item.get("mode", "exclude")
        if len(pattern) > MAX_PATTERN_CHARS:
            raise ValueError(f"SMARTS longer than {MAX_PATTERN_CHARS} characters")
        if mode not in ("exclude", "require"):
            raise ValueError("SMARTS mode must be exclude or require")
        compile_smarts(pattern)
        out.append({"pattern": pattern, "mode": mode})
    return out


def _init(patterns: list[tuple[str, str]]) -> None:
    global _PATTERNS
    _PATTERNS = [(compile_smarts(p), mode == "require") for p, mode in patterns]


def _scan(task: tuple[list[int], list[str], list[int]]) -> tuple[np.ndarray, np.ndarray, int]:
    ids, smiles, centroid = task
    hit_ids, hit_cent = [], []
    for i, s, c in zip(ids, smiles, centroid):
        mol = Chem.MolFromSmiles(s)
        if mol is None:  # library SMILES are round-tripped in S1, so this does not happen
            continue
        if all(mol.HasSubstructMatch(p) == want for p, want in _PATTERNS):
            hit_ids.append(i)
            hit_cent.append(c)
    return np.array(hit_ids, np.uint32), np.array(hit_cent, np.bool_), len(ids)


def job_dir(cfg: Config, job_id: str) -> Path:
    return cfg.work / "jobs" / job_id


def run_job(cfg: Config, config_path: Path, state: StateDB, job_id: str, params: dict) -> dict:
    lib = Library(params["library_path"])
    conn = lib.connect()
    try:
        filters = params.get("filters") or {}
        patterns = [(p["pattern"], p["mode"]) for p in validate_patterns(params["smarts"])]
        n_total = lib.count(conn, **filters)["n"]
        state.job_progress(job_id, 0.0, f"scanning {n_total:,} candidates")
        tasks = (([r[0] for r in rows], [r[1] for r in rows], [r[2] for r in rows])
                 for rows in lib.iter_rows(conn, ["id", "smiles", "is_centroid"], CHUNK, **filters))
        ids, cent, done = [], [], 0
        for hit_ids, hit_cent, n in parallel_map(_scan, tasks, cfg.pipeline.workers, _init, (patterns,)):
            ids.append(hit_ids)
            cent.append(hit_cent)
            done += n
            state.job_progress(job_id, done / max(n_total, 1),
                               f"{done:,} / {n_total:,} scanned, {sum(map(len, ids)):,} matched")
    finally:
        conn.close()
        lib.close()
    ids = np.concatenate(ids) if ids else np.zeros(0, np.uint32)
    cent = np.concatenate(cent) if cent else np.zeros(0, np.bool_)
    order = np.argsort(ids, kind="stable")  # workers finish out of order
    out = job_dir(cfg, job_id)
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "ids.npy", ids[order])
    np.save(out / "centroid.npy", cent[order])
    _prune(cfg, keep=job_id)
    return {"n_candidates": n_total, "n_matched": int(len(ids)), "n_centroids": int(cent.sum()),
            "library_path": params["library_path"], "build_run_id": params.get("build_run_id")}


def load_result(cfg: Config, job_id: str, centroids_only: bool = False) -> np.ndarray:
    out = job_dir(cfg, job_id)
    ids = np.load(out / "ids.npy", mmap_mode="r")
    if centroids_only:
        ids = ids[np.load(out / "centroid.npy")]
    return ids


def _prune(cfg: Config, keep: str) -> None:
    root = cfg.work / "jobs"
    dirs = sorted((d for d in root.iterdir() if d.is_dir() and d.name != keep),
                  key=lambda d: d.stat().st_mtime, reverse=True)
    for d in dirs[KEEP_JOBS - 1:]:
        shutil.rmtree(d, ignore_errors=True)
