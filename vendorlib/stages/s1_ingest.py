"""S1 (steps 1-3): read one vendor's files, keep only structures, desalt + standardize."""

from __future__ import annotations

import logging
import math
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from ..chem import ACTION_NAMES
from ..config import VendorSpec
from ..parallel import parallel_map
from ..readers import init_worker, iter_sdf_tasks, iter_table_tasks, parse_sdf_block, parse_table_chunk

VERSION = "1"
log = logging.getLogger(__name__)

STD_SCHEMA = pa.schema([("smiles", pa.string()), ("clean_action", pa.uint8())])
REJECT_SCHEMA = pa.schema([("file", pa.string()), ("locator", pa.string()),
                           ("input", pa.string()), ("reason", pa.string())])
FLUSH_ROWS = 1_000_000


def run(ctx, vendor: VendorSpec, files: list[Path], subset: int | None) -> dict:
    pp = ctx.cfg.pipeline
    if not files:
        raise FileNotFoundError(f"{vendor.name}: no files match {vendor.files}")
    per_file_limit = math.ceil(subset / len(files)) if subset else None
    sizes = {str(f): f.stat().st_size for f in files}
    total_bytes = sum(sizes.values()) or 1
    progress = {"done_files": 0, "current": 0}

    def tasks():
        for f in files:
            if vendor.format == "sdf":
                it = iter_sdf_tasks(f, pp.sdf_block_bytes, per_file_limit)
            else:
                it = iter_table_tasks(f, vendor, pp.table_chunk_lines, per_file_limit)
            for task, consumed in it:
                progress["current"] = consumed
                yield task
            progress["done_files"] += sizes[str(f)]
            progress["current"] = 0

    func = parse_sdf_block if vendor.format == "sdf" else parse_table_chunk
    salts = str(ctx.cfg.path(ctx.cfg.salts_file)) if ctx.cfg.salts_file else None

    per_file: dict[str, Counter] = {str(f): Counter() for f in files}
    reasons: Counter = Counter()
    actions: Counter = Counter()
    rejects: dict[str, list] = {k: [] for k in REJECT_SCHEMA.names}
    buf_smiles: list[str] = []
    buf_actions = bytearray()

    with pq.ParquetWriter(ctx.out / "std.parquet", STD_SCHEMA, compression="zstd") as writer:
        def flush():
            if buf_smiles:
                writer.write_table(pa.table({"smiles": pa.array(buf_smiles, pa.string()),
                                             "clean_action": pa.array(buf_actions, pa.uint8())},
                                            schema=STD_SCHEMA))
                buf_smiles.clear()
                buf_actions.clear()

        for res in parallel_map(func, tasks(), pp.workers, init_worker, (salts,)):
            c = per_file[res.file]
            c["records"] += res.n_records
            c["ok"] += len(res.smiles)
            c["rejected"] += len(res.rejects)
            buf_smiles.extend(res.smiles)
            buf_actions.extend(res.actions)
            actions.update(res.actions)
            rel = _rel(ctx.cfg.data_root, res.file)
            for locator, inp, reason in res.rejects:
                reasons[reason] += 1
                rejects["file"].append(rel)
                rejects["locator"].append(locator)
                rejects["input"].append(inp)
                rejects["reason"].append(reason)
            if len(buf_smiles) >= FLUSH_ROWS:
                flush()
            ctx.report((progress["done_files"] + progress["current"]) / total_bytes,
                       f"{sum(x['records'] for x in per_file.values()):,} records")
        flush()

    pq.write_table(pa.table(rejects, schema=REJECT_SCHEMA), ctx.out / "rejects.parquet",
                   compression="zstd")

    n_rec = sum(c["records"] for c in per_file.values())
    n_ok = sum(c["ok"] for c in per_file.values())
    n_rej = sum(c["rejected"] for c in per_file.values())
    if n_ok + n_rej != n_rec:
        raise RuntimeError(f"{vendor.name}: ok {n_ok} + rejected {n_rej} != records {n_rec}")
    summary = {
        "vendor": vendor.name,
        "records": n_rec, "ok": n_ok, "rejected": n_rej,
        "reject_reasons": dict(reasons),
        "clean_actions": {ACTION_NAMES[k]: v for k, v in sorted(actions.items())},
        "files": [{"file": _rel(ctx.cfg.data_root, f), "size": sizes[f], **per_file[f]} for f in per_file],
        "subset": subset,
    }
    log.info("%s: %s records, %s ok, %s rejected %s; actions %s", vendor.name, f"{n_rec:,}",
             f"{n_ok:,}", f"{n_rej:,}", dict(reasons), summary["clean_actions"])
    return summary


def _rel(root: Path, path: str) -> str:
    try:
        return str(Path(path).relative_to(root.resolve()))
    except ValueError:
        return str(path)
