"""S7 (steps 7-8): substructure flags (filter.csv, PAINS, halogens) and MW / LogP.

Runs on every unique SMILES from S2, so it can overlap with the GPU stage.
"""

from __future__ import annotations

import json
import logging

import pyarrow as pa
import pyarrow.parquet as pq
import polars as pl
from rdkit import Chem

from ..chem import Featurizer, load_custom_filters
from ..parallel import parallel_map

VERSION = "1"
log = logging.getLogger(__name__)
CHUNK = 20_000
_ARROW = {"REAL": pa.float64(), "INTEGER": pa.int32(), "TEXT": pa.string()}

_FEAT: Featurizer | None = None


def _init(custom_filters) -> None:
    global _FEAT
    _FEAT = Featurizer(custom_filters)


def _chunk(task: tuple[int, list[str]]):
    start, smiles = task
    rows = []
    for s in smiles:
        mol = Chem.MolFromSmiles(s)
        if mol is None:
            raise ValueError(f"S7: RDKit cannot re-parse standardized SMILES {s!r}")
        rows.append(_FEAT.featurize(mol))
    return start, rows


def run(ctx, workers: int | None = None) -> dict:
    custom = load_custom_filters(ctx.cfg.path(ctx.cfg.filters_csv))
    cols = Featurizer.columns(custom)
    schema = pa.schema([("mol_idx", pa.uint32())] + [(c, _ARROW[t]) for c, t in cols])
    smiles = pl.read_parquet(ctx.inputs["s2"] / "unique.parquet", columns=["smiles"])["smiles"].to_list()
    n = len(smiles)
    tasks = ((s, smiles[s:s + CHUNK]) for s in range(0, n, CHUNK))
    flagged = {c: 0 for c, t in cols if t == "INTEGER"}
    done = 0
    with pq.ParquetWriter(ctx.out / "props.parquet", schema, compression="zstd") as writer:
        for start, rows in parallel_map(_chunk, tasks, workers or ctx.cfg.pipeline.workers, _init, (custom,)):
            columns = list(zip(*rows))
            data = {"mol_idx": pa.array(range(start, start + len(rows)), pa.uint32())}
            for (c, t), values in zip(cols, columns):
                data[c] = pa.array(values, _ARROW[t])
                if t == "INTEGER":
                    flagged[c] += sum(1 for v in values if v)
            writer.write_table(pa.table(data, schema=schema))
            done += len(rows)
            ctx.report(done / max(n, 1), f"{done:,}/{n:,} molecules")
    (ctx.out / "filters.json").write_text(json.dumps([{"name": c, "smarts": s} for c, s in custom], indent=1))
    log.info("props: %s molecules; flagged %s", f"{n:,}", flagged)
    return {"n_molecules": n, "n_flagged_on_unique": flagged,
            "custom_filters": [c for c, _ in custom]}
