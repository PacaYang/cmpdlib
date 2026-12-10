"""S6 (step 6): inside each cluster, collapse molecules with similarity = 1 to one representative
and merge their vendor sources.

Similarity = 1 means identical Morgan bit fingerprints. Bit fingerprints ignore feature counts,
so ring/chain homologs (cyclopentane vs cyclohexane, crown ethers) can share every bit; molecules
therefore merge only when they also share chem.parent_key (same compound once stereochemistry
and isotope labels are removed). Stereoisomers and isotope-labelled forms merge; homologs stay.

Representative order: no isotope labels, then the cluster centroid, then most vendors, then
shortest SMILES, then lexicographic. The group holding the Butina centroid supplies the
cluster's is_centroid row (same fingerprint, so the same neighbours). Removed molecules are
kept in members.parquet (-> merged_members table).
"""

from __future__ import annotations

import logging

import numpy as np
import polars as pl
from rdkit import Chem

from ..chem import parent_key
from ..parallel import parallel_map

VERSION = "2"
log = logging.getLogger(__name__)
QC_EXAMPLES = 50
CHUNK = 20_000


def _identity(task: tuple[int, list[str]]):
    """(stereo-stripped SMILES, parent_key, has isotope label) per SMILES."""
    start, smiles = task
    achiral, parent, iso = [], [], []
    for s in smiles:
        m = Chem.MolFromSmiles(s)
        parent.append(parent_key(m))
        iso.append(any(a.GetIsotope() for a in m.GetAtoms()))
        Chem.RemoveStereochemistry(m)
        achiral.append(Chem.MolToSmiles(m))
    return start, achiral, parent, iso


def identity_keys(smiles: list[str], workers: int) -> tuple[list[str], list[str], list[bool]]:
    achiral, parent, iso = [""] * len(smiles), [""] * len(smiles), [False] * len(smiles)
    tasks = ((s, smiles[s:s + CHUNK]) for s in range(0, len(smiles), CHUNK))
    for start, a, p, i in parallel_map(_identity, tasks, workers):
        achiral[start:start + len(a)] = a
        parent[start:start + len(p)] = p
        iso[start:start + len(i)] = i
    return achiral, parent, iso


def run(ctx) -> dict:
    s2, s3, s5 = ctx.inputs["s2"], ctx.inputs["s3"], ctx.inputs["s5"]
    mol_fp = np.load(s3 / "mol_fp.npy")
    maxidx = pl.read_parquet(s3 / "fp_groups.parquet", columns=["maxidx"])["maxidx"].to_numpy()
    fp_cluster = np.load(s5 / "fp_cluster.npy")
    centroid_fp = np.load(s5 / "centroid_fp.npy")
    centroid_mol = maxidx[centroid_fp]

    cluster = fp_cluster[mol_fp]
    df = (pl.read_parquet(s2 / "unique.parquet")  # rows are in mol_idx order
          .with_columns(pl.Series("fp_id", mol_fp), pl.Series("cluster_id", cluster.astype(np.int32)))
          .with_columns((pl.col("mol_idx") == pl.Series(centroid_mol[cluster].astype(np.uint32)))
                        .alias("is_centroid")))

    # Identity keys are only needed where a fingerprint is shared; singletons keep "".
    ctx.report(0.1, "identity keys for identical-fingerprint groups")
    multi = np.flatnonzero(np.bincount(mol_fp)[mol_fp] > 1)
    achiral, parent, iso = identity_keys(df["smiles"].gather(multi).to_list(), ctx.cfg.pipeline.workers)
    keys = pl.DataFrame({"mol_idx": multi.astype(np.uint32), "parent": parent,
                         "achiral": achiral, "has_iso": iso},
                        schema={"mol_idx": pl.UInt32, "parent": pl.String,
                                "achiral": pl.String, "has_iso": pl.Boolean})
    df = (df.join(keys, on="mol_idx", how="left")
          .with_columns(pl.col("parent").fill_null(""), pl.col("achiral").fill_null(""),
                        pl.col("has_iso").fill_null(False)))

    ctx.report(0.6, "choosing representatives")
    group = ["fp_id", "parent"]
    df = (df.with_columns(pl.col("vendor_mask").bitwise_count_ones().alias("_nv"),
                          pl.col("smiles").str.len_bytes().alias("_len"))
          .sort([*group, "has_iso", "is_centroid", "_nv", "_len", "smiles"],
                descending=[False, False, False, True, True, False, False])
          .with_columns(pl.struct(group).is_first_distinct().alias("_rep"))
          .drop("_nv", "_len"))

    survivors = (df.group_by(group, maintain_order=True)
                 .agg(pl.col("mol_idx").first(), pl.col("smiles").first(),
                      pl.col("vendor_mask").bitwise_or(),
                      pl.col("cluster_id").first(), pl.col("is_centroid").any(),
                      (pl.len() - 1).cast(pl.UInt32).alias("n_merged"),
                      pl.col("smiles").slice(1).str.join("|").alias("merged_smiles"),
                      pl.col("achiral").n_unique().alias("_n_forms"))
                 .with_columns(pl.when(pl.col("n_merged") > 0).then(pl.col("merged_smiles"))
                               .otherwise(None).alias("merged_smiles")))
    rep_of = df.filter(pl.col("_rep")).select(*group, pl.col("mol_idx").alias("rep_mol_idx"))
    members = (df.filter(~pl.col("_rep"))
               .join(rep_of, on=group, how="left")
               .select("smiles", "rep_mol_idx", "vendor_mask"))
    n_centroids = int(survivors["is_centroid"].sum())
    if n_centroids != len(centroid_fp):
        raise RuntimeError(f"S6: {n_centroids} centroids survived, expected {len(centroid_fp)}")

    ctx.report(0.8, "QC")
    merged = survivors.filter(pl.col("n_merged") > 0)
    split = (survivors.group_by("fp_id").agg(pl.len().alias("n"), pl.col("smiles").sort().head(4))
             .filter(pl.col("n") > 1).sort("fp_id"))
    n_unique_fp = int(df["fp_id"].n_unique())

    before = np.bincount(cluster, minlength=len(centroid_fp))
    survivors.drop(*group, "_n_forms").write_parquet(ctx.out / "survivors.parquet", compression="zstd")
    members.write_parquet(ctx.out / "members.parquet", compression="zstd")
    np.save(ctx.out / "cluster_size_before.npy", before.astype(np.int64))
    summary = {
        "n_before": df.height, "n_survivors": survivors.height, "n_removed": members.height,
        "n_groups_merged": merged.height,
        "n_groups_stereo_only": int((merged["_n_forms"] == 1).sum()),
        "n_groups_with_isotopes": int((merged["_n_forms"] > 1).sum()),
        "n_fp_groups_split": split.height,
        "n_kept_separate": survivors.height - n_unique_fp,
        "examples_kept_separate": split["smiles"].head(QC_EXAMPLES).to_list(),
    }
    log.info("collapse: %s -> %s molecules (%s merged into representatives; %s identical-FP groups kept apart)",
             f"{df.height:,}", f"{survivors.height:,}", f"{members.height:,}", f"{split.height:,}")
    return summary
