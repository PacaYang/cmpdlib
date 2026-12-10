"""S2 (step 4): compile all vendors, exact-SMILES dedup, OR vendor bits together."""

from __future__ import annotations

import json
import logging

import polars as pl

VERSION = "1"
log = logging.getLogger(__name__)


def run(ctx, vendors: list[str]) -> dict:
    frames = [
        pl.scan_parquet(ctx.inputs[f"s1:{name}"] / "std.parquet")
        .select("smiles")
        .with_columns(pl.lit(1 << bit, dtype=pl.UInt32).alias("vendor_mask"))
        for bit, name in enumerate(vendors)
    ]
    ctx.report(0.05, "grouping")
    # Per-vendor de-dup first keeps the global group_by small, then OR the bits across vendors.
    per_vendor = [f.unique(subset="smiles") for f in frames]
    df = (pl.concat(per_vendor)
          .group_by("smiles")
          .agg(pl.col("vendor_mask").bitwise_or())
          .sort("smiles")
          .with_row_index("mol_idx")
          .collect())
    ctx.report(0.8, "writing")
    df.write_parquet(ctx.out / "unique.parquet", compression="zstd")

    overlap = (df.group_by("vendor_mask").len().sort("vendor_mask")
               .with_columns(pl.col("vendor_mask").map_elements(
                   lambda m: "|".join(n for b, n in enumerate(vendors) if m >> b & 1),
                   return_dtype=pl.String).alias("vendors")))
    per_vendor_unique = {name: int(df.filter((pl.col("vendor_mask") & (1 << bit)) != 0).height)
                         for bit, name in enumerate(vendors)}
    exclusive = {name: int(df.filter(pl.col("vendor_mask") == (1 << bit)).height)
                 for bit, name in enumerate(vendors)}
    (ctx.out / "vendors.json").write_text(json.dumps(
        [{"bit": b, "name": n} for b, n in enumerate(vendors)], indent=1))
    summary = {
        "n_unique": df.height,
        "per_vendor_unique": per_vendor_unique,
        "exclusive": exclusive,
        "overlap": {r["vendors"]: r["len"] for r in overlap.iter_rows(named=True)},
    }
    log.info("dedup: %s unique SMILES; per vendor %s", f"{df.height:,}", per_vendor_unique)
    return summary
