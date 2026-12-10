"""S8: write the library SQLite DB and a row-aligned fingerprint file."""

from __future__ import annotations

import json
import logging
import sqlite3

import numpy as np
import polars as pl
from numpy.lib.format import open_memmap

from .. import __version__
from ..chem import FP_BIT_ORDER, HALOGENS, RDKIT_VERSION, STD_VERSION, Featurizer, load_custom_filters
from ..config import file_digest
from ..db import INDEXES, create_schema

VERSION = "1"
log = logging.getLogger(__name__)
BATCH = 200_000


def _vendor_names(masks: pl.Series, vendors: list[dict]) -> pl.Series:
    lut = {int(m): "|".join(v["name"] for v in vendors if int(m) >> v["bit"] & 1)
           for m in masks.unique().to_list()}
    return masks.replace_strict(lut, return_dtype=pl.String)


def _insert(conn, table: str, df: pl.DataFrame, report=None, base=0.0, span=0.0):
    cols = df.columns
    sql = f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
    for s in range(0, df.height, BATCH):
        conn.executemany(sql, df.slice(s, BATCH).iter_rows())
        if report:
            report(base + span * min(1.0, (s + BATCH) / max(df.height, 1)), f"{table}: {s + BATCH:,} rows")


def run(ctx, stage_summaries: dict, vendor_files: dict) -> dict:
    s2, s3, s6, s7 = (ctx.inputs[k] for k in ("s2", "s3", "s6", "s7"))
    vendors = json.loads((s2 / "vendors.json").read_text())
    custom = load_custom_filters(ctx.cfg.path(ctx.cfg.filters_csv))
    prop_cols = Featurizer.columns(custom)

    survivors = pl.read_parquet(s6 / "survivors.parquet")
    props = pl.read_parquet(s7 / "props.parquet")
    lib = (survivors.join(props, on="mol_idx", how="left")
           .sort(["cluster_id", "is_centroid", "smiles"], descending=[False, True, False])
           .with_row_index("id", offset=1))
    if lib["mw"].null_count():
        raise RuntimeError("S8: some survivors have no properties (S7 / S6 mismatch)")
    lib = lib.with_columns(
        _vendor_names(lib["vendor_mask"], vendors).alias("vendors"),
        pl.col("vendor_mask").bitwise_count_ones().cast(pl.Int32).alias("n_vendors"),
        pl.col("is_centroid").cast(pl.Int8),
    )
    id_of = lib.select("mol_idx", "id")

    db_path = ctx.out / "library.db"
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA journal_mode=OFF")
    conn.execute("PRAGMA synchronous=OFF")
    conn.execute("PRAGMA cache_size=-1000000")
    columns = create_schema(conn, prop_cols)

    ctx.report(0.02, "molecules")
    _insert(conn, "molecules", lib.select(columns), ctx.report, 0.02, 0.6)

    ctx.report(0.65, "merged members")
    members = pl.read_parquet(s6 / "members.parquet")
    members = members.join(id_of.rename({"mol_idx": "rep_mol_idx", "id": "mol_id"}), on="rep_mol_idx")
    members = members.with_columns(_vendor_names(members["vendor_mask"], vendors).alias("vendors"))
    _insert(conn, "merged_members", members.select("smiles", "mol_id", "vendors", "vendor_mask"))

    ctx.report(0.75, "clusters")
    before = np.load(s6 / "cluster_size_before.npy")
    clusters = (lib.group_by("cluster_id")
                .agg(pl.col("id").filter(pl.col("is_centroid") == 1).first().alias("centroid_id"),
                     pl.len().alias("n_molecules"))
                .sort("cluster_id")
                .with_columns(pl.Series("n_before_collapse", before)))
    if clusters.height != len(before) or clusters["centroid_id"].null_count():
        raise RuntimeError("S8: cluster table inconsistent with S5/S6 output")
    _insert(conn, "clusters", clusters.select("cluster_id", "centroid_id", "n_molecules", "n_before_collapse"))

    ctx.report(0.8, "metadata")
    flag_rows = [("pains", "pains", "RDKit FilterCatalog PAINS (A+B+C)")]
    flag_rows += [(name, "halogen", f"count of element Z={z}") for name, z in HALOGENS]
    flag_rows += [(name, "smarts", smarts) for name, smarts in custom]
    conn.executemany("INSERT INTO filter_defs VALUES (?,?,?,?)",
                     [(n, k, d, int((lib[n] > 0).sum())) for n, k, d in flag_rows])

    s1 = {v["name"]: stage_summaries[f"s1:{v['name']}"] for v in vendors}
    s2sum = stage_summaries["s2"]
    for v in vendors:
        n_final = int(((lib["vendor_mask"] & (1 << v["bit"])) != 0).sum())
        conn.execute("INSERT INTO vendors VALUES (?,?,?,?,?,?,?,?)",
                     (v["bit"] + 1, v["bit"], v["name"], json.dumps(vendor_files[v["name"]]),
                      s1[v["name"]]["records"], s1[v["name"]]["ok"],
                      s2sum["per_vendor_unique"][v["name"]], n_final))

    final_overlap = (lib.group_by("vendors").len().sort("len", descending=True))
    stats = {
        "counts": {"records": sum(s["records"] for s in s1.values()),
                   "valid": sum(s["ok"] for s in s1.values()),
                   "unique_smiles": s2sum["n_unique"],
                   "unique_fingerprints": stage_summaries["s3"]["n_unique_fp"],
                   "final_molecules": lib.height,
                   "merged_members": members.height,
                   "clusters": clusters.height},
        "ingest": {name: {k: s[k] for k in ("records", "ok", "rejected", "reject_reasons", "clean_actions")}
                   for name, s in s1.items()},
        "vendor_overlap_unique_smiles": s2sum["overlap"],
        "vendor_overlap_final": {r["vendors"]: r["len"] for r in final_overlap.iter_rows(named=True)},
        "fingerprints": stage_summaries["s3"],
        "neighbors": stage_summaries["s4"],
        "clustering": stage_summaries["s5"],
        "collapse": stage_summaries["s6"],
        "flags_final": {n: int((lib[n] > 0).sum()) for n, _, _ in flag_rows},
    }
    conn.executemany("INSERT INTO stats VALUES (?,?)", [(k, json.dumps(v)) for k, v in stats.items()])

    pp = ctx.cfg.pipeline
    info = {
        "run_id": ctx.run_id, "vendorlib_version": __version__, "rdkit_version": RDKIT_VERSION,
        "standardization": f"{STD_VERSION}: Cleanup > SaltRemover(default Salts.txt"
                           f"{' + ' + str(ctx.cfg.salts_file) if ctx.cfg.salts_file else ''})"
                           " > LargestFragmentChooser > Uncharger > MolToSmiles(isomeric)",
        "fingerprint": json.dumps({"type": "morgan", "radius": pp.fp_radius, "bits": pp.fp_bits,
                                   "chirality": False, "bit_order": FP_BIT_ORDER,
                                   "file": "fingerprints.npy (row = molecules.id - 1)"}),
        "clustering": json.dumps({"method": "Taylor-Butina (RDKit ClusterData semantics, reordering=False)",
                                  "similarity_cutoff": pp.similarity_cutoff}),
        "filters_csv_hash": file_digest(ctx.cfg.path(ctx.cfg.filters_csv)),
        "stage_keys": json.dumps(ctx.upstream_keys),
    }
    conn.executemany("INSERT INTO build_info VALUES (?,?)", [(k, str(v)) for k, v in info.items()])

    ctx.report(0.85, "indexes")
    conn.executescript(INDEXES)
    conn.execute("ANALYZE")
    conn.commit()
    conn.close()

    ctx.report(0.92, "fingerprints file")
    fp = np.load(s3 / "fp.npy", mmap_mode="r")
    order = lib["mol_idx"].to_numpy()
    out = open_memmap(ctx.out / "fingerprints.npy", mode="w+", dtype=np.uint8, shape=(len(order), fp.shape[1]))
    for s in range(0, len(order), 1_000_000):
        chunk = order[s:s + 1_000_000]
        sidx = np.argsort(chunk)  # read the memmap in ascending order, then put rows back
        block = np.empty((len(chunk), fp.shape[1]), np.uint8)
        block[sidx] = fp[chunk[sidx]]
        out[s:s + len(chunk)] = block
    out.flush()
    log.info("export: %s molecules, %s clusters -> %s", f"{lib.height:,}", f"{clusters.height:,}", db_path)
    return stats["counts"]
