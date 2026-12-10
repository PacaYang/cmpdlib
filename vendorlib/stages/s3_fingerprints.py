"""S3 (step 5a): Morgan fingerprints, packed; group identical fingerprints for S4/S5/S6."""

from __future__ import annotations

import hashlib
import logging

import numpy as np
import polars as pl
from numpy.lib.format import open_memmap
from rdkit import Chem

from ..chem import Fingerprinter
from ..parallel import parallel_map

VERSION = "1"
log = logging.getLogger(__name__)
CHUNK = 50_000

_FPR: Fingerprinter | None = None


def _init(radius: int, nbits: int) -> None:
    global _FPR
    _FPR = Fingerprinter(radius, nbits)


def _fp_chunk(task: tuple[int, list[str]]):
    start, smiles = task
    nbytes = _FPR.nbits // 8
    out = np.empty((len(smiles), nbytes), np.uint8)
    hashes = np.empty((len(smiles), 2), np.uint64)
    for i, smi in enumerate(smiles):
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            raise ValueError(f"S3: RDKit cannot re-parse standardized SMILES {smi!r}")
        out[i] = _FPR.packed(mol)
        hashes[i] = np.frombuffer(hashlib.blake2b(out[i].tobytes(), digest_size=16).digest(), np.uint64)
    pc = np.unpackbits(out, axis=1).sum(axis=1, dtype=np.uint16)
    return start, out, pc, hashes


def compute_fps(smiles: list[str], radius: int, nbits: int, workers: int, out_path, report=None):
    """Write packed fingerprints to out_path (N x nbits/8 uint8); return popcounts and hashes."""
    n = len(smiles)
    fp = open_memmap(out_path, mode="w+", dtype=np.uint8, shape=(n, nbits // 8))
    pc = np.zeros(n, np.uint16)
    hashes = np.zeros((n, 2), np.uint64)
    tasks = ((s, smiles[s:s + CHUNK]) for s in range(0, n, CHUNK))
    done = 0
    for start, arr, p, h in parallel_map(_fp_chunk, tasks, workers, _init, (radius, nbits)):
        k = len(arr)
        fp[start:start + k] = arr
        pc[start:start + k] = p
        hashes[start:start + k] = h
        done += k
        if report:
            report(0.85 * done / max(n, 1), f"{done:,}/{n:,} fingerprints")
    fp.flush()
    return fp, pc, hashes


def run(ctx) -> dict:
    pp = ctx.cfg.pipeline
    uniq = pl.read_parquet(ctx.inputs["s2"] / "unique.parquet", columns=["mol_idx", "smiles"])
    smiles = uniq["smiles"].to_list()
    n = len(smiles)
    del uniq
    fp, pc, hashes = compute_fps(smiles, pp.fp_radius, pp.fp_bits, pp.workers,
                                 ctx.out / "fp.npy", ctx.report)
    del smiles
    if n and pc.min() == 0:
        raise RuntimeError("S3: found an all-zero fingerprint (empty molecule slipped through S1)")
    if pp.fp_bits > 2048 and n and pc.max() > 2048:
        raise RuntimeError("S3: popcount > 2048 breaks fp16 exactness in S4")

    ctx.report(0.88, "grouping identical fingerprints")
    meta = pl.DataFrame({"mol_idx": np.arange(n, dtype=np.uint32), "pc": pc,
                         "h1": hashes[:, 0], "h2": hashes[:, 1]})
    groups = (meta.group_by(["h1", "h2"])
              .agg(pl.col("pc").first(), pl.len().cast(pl.UInt32).alias("mult"),
                   pl.col("mol_idx").max().alias("maxidx"), pl.col("mol_idx").min().alias("rep"))
              .sort(["pc", "h1", "h2"])
              .with_row_index("fp_id"))
    mol_fp = (meta.select("mol_idx", "h1", "h2")
              .join(groups.select("h1", "h2", "fp_id"), on=["h1", "h2"], how="left")
              .sort("mol_idx")["fp_id"].to_numpy().astype(np.uint32))
    np.save(ctx.out / "mol_fp.npy", mol_fp)
    groups.drop("h1", "h2").write_parquet(ctx.out / "fp_groups.parquet")
    u = groups.height

    ctx.report(0.92, f"writing {u:,} unique fingerprints")
    rep = groups["rep"].to_numpy()
    uniq_fp = open_memmap(ctx.out / "fp_unique.npy", mode="w+", dtype=np.uint8, shape=(u, fp.shape[1]))
    step = 1_000_000
    for s in range(0, u, step):
        uniq_fp[s:s + step] = fp[rep[s:s + step]]
    uniq_fp.flush()
    np.save(ctx.out / "pc_unique.npy", groups["pc"].to_numpy().astype(np.uint16))

    # Guard against 128-bit hash collisions: every member must equal its group's stored bytes.
    ctx.report(0.96, "verifying fingerprint groups")
    multi = np.flatnonzero(groups["mult"].to_numpy()[mol_fp] > 1)
    for s in range(0, len(multi), step):
        idx = multi[s:s + step]
        if not np.array_equal(fp[idx], uniq_fp[mol_fp[idx]]):
            raise RuntimeError("S3: fingerprint hash collision detected")

    mult = groups["mult"].to_numpy()
    summary = {"n_molecules": n, "n_unique_fp": u,
               "n_in_identical_groups": int((mult[mult > 1]).sum()),
               "n_identical_groups": int((mult > 1).sum()),
               "max_group": int(mult.max()) if u else 0,
               "popcount": {"min": int(pc.min()) if n else 0, "median": float(np.median(pc)) if n else 0,
                            "max": int(pc.max()) if n else 0}}
    log.info("fingerprints: %s molecules, %s unique FPs", f"{n:,}", f"{u:,}")
    return summary
