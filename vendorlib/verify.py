"""Independent checks of a published build against its stage outputs and the raw files."""

from __future__ import annotations

import gzip
import json
import logging
import time

import numpy as np
import polars as pl
from numba import njit, prange
from rdkit import Chem, DataStructs

from .chem import Featurizer, Fingerprinter, load_custom_filters, parent_key
from .config import Config
from .db import Library
from .readers import table_column_index
from .runner import DIRS
from .stages.s4_neighbors import load_pairs

log = logging.getLogger(__name__)


@njit(inline="always")
def _popcount64(x):
    x = x - ((x >> np.uint64(1)) & np.uint64(0x5555555555555555))
    x = (x & np.uint64(0x3333333333333333)) + ((x >> np.uint64(2)) & np.uint64(0x3333333333333333))
    x = (x + (x >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return (x * np.uint64(0x0101010101010101)) >> np.uint64(56)


@njit(parallel=True, cache=True)
def _neighbors_cpu(words, pc, i, lo, hi, p, q):
    """Rows in [lo, hi) (other than i) with (p+q)*c >= p*(a+b), i.e. Tanimoto >= p/q."""
    width = hi - lo
    hit = np.zeros(width, np.bool_)
    for r in prange(width):
        row = lo + r
        c = 0
        for w in range(words.shape[1]):
            c += _popcount64(words[i, w] & words[row, w])
        if row != i and (p + q) * c >= p * (np.int64(pc[i]) + np.int64(pc[row])):
            hit[r] = True
    return np.flatnonzero(hit) + lo


def _count_records(path, spec) -> int:
    opener = gzip.open if path.suffix == ".gz" else open
    n = 0
    with opener(path, "rb") as fh:
        if spec.format == "sdf":
            for line in fh:
                if line.startswith(b"$$$$"):
                    n += 1
        else:
            if spec.header:
                fh.readline()
            for line in fh:
                if line.strip():
                    n += 1
    return n


def verify(cfg: Config, subset: bool = False, n_check: int = 1000, seed: int = 0) -> dict:
    t0 = time.monotonic()
    rng = np.random.default_rng(seed)
    lib_path = cfg.output / ("subset" if subset else "") / "library.db"
    lib = Library(lib_path)
    info = lib.build_info()
    keys = info["stage_keys"]
    d = {k: cfg.work / "stages" / DIRS[k.split(":")[0]] / v for k, v in keys.items()}
    summ = {k: json.loads((p / "stage.json").read_text())["summary"] for k, p in d.items()
            if (p / "stage.json").exists()}
    checks: dict[str, dict] = {}

    def check(name, ok, **detail):
        checks[name] = {"ok": bool(ok), **detail}
        log.info("verify %-28s %s %s", name, "OK " if ok else "FAIL", detail if not ok else "")

    # 1. raw record counts (independent re-count of the input files)
    if not subset:
        for v in lib.vendors():
            spec = cfg.vendor(v["name"])
            raw = sum(_count_records(cfg.path(f), spec) for f in v["files"])
            check(f"records_{v['name']}", raw == v["n_records"], raw=raw, ingested=v["n_records"])

    # 2. bookkeeping between stages and DB
    n_mol = lib.conn.execute("SELECT COUNT(*) FROM molecules").fetchone()[0]
    n_mem = lib.conn.execute("SELECT COUNT(*) FROM merged_members").fetchone()[0]
    n_cl = lib.conn.execute("SELECT COUNT(*) FROM clusters").fetchone()[0]
    n_cent = lib.conn.execute("SELECT COUNT(*) FROM molecules WHERE is_centroid = 1").fetchone()[0]
    check("counts", n_mol == summ["s6"]["n_survivors"] and n_mol + n_mem == summ["s2"]["n_unique"]
          and n_cl == summ["s5"]["n_clusters"] == n_cent,
          molecules=n_mol, merged=n_mem, unique_smiles=summ["s2"]["n_unique"], clusters=n_cl, centroids=n_cent)
    bad_cent = lib.conn.execute(
        "SELECT COUNT(*) FROM clusters c JOIN molecules m ON m.id = c.centroid_id"
        " WHERE m.cluster_id != c.cluster_id OR m.is_centroid != 1").fetchone()[0]
    check("centroid_links", bad_cent == 0, bad=bad_cent)

    # 3. GPU neighbour lists vs an independent CPU popcount scan
    s3 = d["s3"]
    ufp = np.load(s3 / "fp_unique.npy", mmap_mode="r")
    upc = np.load(s3 / "pc_unique.npy")
    frac = cfg.pipeline.cutoff_fraction()
    p, q = frac.numerator, frac.denominator
    u = len(upc)
    q_idx = np.sort(rng.choice(u, size=min(n_check, u), replace=False))
    words = np.ascontiguousarray(ufp).view(np.uint64)
    gpu_nb = {int(i): set() for i in q_idx}
    for shard in load_pairs(d["s4"]):
        sh = np.asarray(shard)
        for a, b in ((0, 1), (1, 0)):
            for i, j in sh[np.isin(sh[:, a], q_idx)][:, [a, b]]:
                gpu_nb[int(i)].add(int(j))
    mismatch = 0
    for i in q_idx:
        lo = int(np.searchsorted(upc, -(-p * int(upc[i]) // q), side="left"))
        hi = int(np.searchsorted(upc, (q * int(upc[i])) // p, side="right"))
        if set(_neighbors_cpu(words, upc, int(i), lo, hi, p, q).tolist()) != gpu_nb[int(i)]:
            mismatch += 1
    check("neighbors_vs_cpu", mismatch == 0, queries=len(q_idx), mismatched=mismatch)

    # 4. every sampled member is >= cutoff to its centroid (RDKit, recomputed from SMILES)
    pp = cfg.pipeline
    fpr = Fingerprinter(pp.fp_radius, pp.fp_bits)
    n = min(10 * n_check, n_mol)
    ids = rng.choice(np.arange(1, n_mol + 1), size=n, replace=False)
    rows = lib.conn.execute(
        f"SELECT m.id, m.smiles, c.smiles AS cs FROM molecules m JOIN clusters k ON k.cluster_id = m.cluster_id"
        f" JOIN molecules c ON c.id = k.centroid_id WHERE m.id IN ({','.join(map(str, ids.tolist()))})").fetchall()
    worst = 1.0
    below = 0
    for r in rows:
        sim = DataStructs.TanimotoSimilarity(fpr.gen.GetFingerprint(Chem.MolFromSmiles(r["smiles"])),
                                             fpr.gen.GetFingerprint(Chem.MolFromSmiles(r["cs"])))
        worst = min(worst, sim)
        below += (1 - sim) > 1 - pp.similarity_cutoff + 1e-12
    check("member_centroid_similarity", below == 0, sampled=len(rows), min_similarity=round(worst, 4))

    # 5. step 6 rule: survivors sharing a fingerprint must be different compounds (parent_key)
    fps = np.load(lib_path.parent / "fingerprints.npy", mmap_mode="r")
    coef = rng.integers(1, 2 ** 63, size=fps.shape[1] // 8, dtype=np.uint64) | np.uint64(1)
    hashes = np.empty(len(fps), np.uint64)
    for s in range(0, len(fps), 500_000):
        hashes[s:s + 500_000] = (np.asarray(fps[s:s + 500_000]).view(np.uint64) * coef).sum(axis=1)
    order = np.argsort(hashes, kind="stable")
    sh = hashes[order]
    starts = np.flatnonzero(np.r_[True, sh[1:] != sh[:-1]])
    ends = np.r_[starts[1:], len(sh)]
    shared: list[np.ndarray] = []  # row indices of survivors with byte-identical fingerprints
    big = (ends - starts) > 1
    for s, e in zip(starts[big], ends[big]):
        rows_ = np.sort(order[s:e])
        _, inv = np.unique(np.asarray(fps[rows_]), axis=0, return_inverse=True)
        inv = inv.ravel()
        shared += [rows_[inv == g] for g in np.flatnonzero(np.bincount(inv) > 1)]
    need = np.concatenate(shared) + 1 if shared else np.array([], np.int64)
    smi_of = {r["id"]: r["smiles"] for r in lib.rows_by_ids(need, columns=["id", "smiles"])}
    same_parent = sum(
        len({parent_key(Chem.MolFromSmiles(smi_of[int(i) + 1])) for i in grp}) < len(grp) for grp in shared)
    check("distinct_survivors", same_parent == 0 and len(fps) == n_mol, rows=len(fps),
          shared_fp_groups=len(shared), groups_with_same_compound=same_parent)

    # 5b. every sampled merged member is the same compound with the same FP as its representative,
    #     and its vendors are included in the representative's vendors
    max_rowid = lib.conn.execute("SELECT MAX(rowid) FROM merged_members").fetchone()[0] or 0
    picks = rng.choice(np.arange(1, max_rowid + 1), size=min(10 * n_check, max_rowid), replace=False)
    bad_members = 0
    rows = []
    for s in range(0, len(picks), 900):
        part = [int(x) for x in picks[s:s + 900]]
        rows += lib.conn.execute(
            "SELECT mm.smiles AS ms, mm.vendor_mask AS mv, m.smiles AS rs, m.vendor_mask AS rv"
            " FROM merged_members mm JOIN molecules m ON m.id = mm.mol_id"
            f" WHERE mm.rowid IN ({','.join('?' * len(part))})", part).fetchall()
    for r in rows:
        mm, rm = Chem.MolFromSmiles(r["ms"]), Chem.MolFromSmiles(r["rs"])
        if (not np.array_equal(fpr.packed(mm), fpr.packed(rm)) or parent_key(mm) != parent_key(rm)
                or (r["mv"] & ~r["rv"])):
            bad_members += 1
    check("merged_members_match_rep", bad_members == 0 and len(rows) == len(picks),
          sampled=len(rows), mismatched=bad_members)

    sample = rng.choice(np.arange(1, n_mol + 1), size=min(10 * n_check, n_mol), replace=False)
    smi = dict(lib.conn.execute(f"SELECT id, smiles FROM molecules WHERE id IN ({','.join(map(str, sample.tolist()))})"))
    bad_fp = sum(not np.array_equal(fpr.packed(Chem.MolFromSmiles(smi[int(i)])), fps[int(i) - 1]) for i in sample)
    check("fingerprints_match_smiles", bad_fp == 0, sampled=len(sample), mismatched=bad_fp)

    # 6. flags / properties recomputed for a sample
    custom = load_custom_filters(cfg.path(cfg.filters_csv))
    feat = Featurizer(custom)
    cols = [c for c, _ in Featurizer.columns(custom)]
    rows = lib.conn.execute(f"SELECT smiles, {', '.join(cols)} FROM molecules WHERE id IN "
                            f"({','.join(map(str, sample[: 2 * n_check].tolist()))})").fetchall()
    bad_props = 0
    for r in rows:
        vals = feat.featurize(Chem.MolFromSmiles(r["smiles"]))
        for c, v in zip(cols, vals):
            if (abs(r[c] - v) > 1e-6) if isinstance(v, float) else (r[c] != v):
                bad_props += 1
                break
    check("properties_recomputed", bad_props == 0, sampled=len(rows), mismatched=bad_props)

    # 7. vendor merge: every vendor bit set in a molecule's mask is listed by name
    vend = {r["bit"]: r["name"] for r in lib.vendors()}
    rows = lib.conn.execute("SELECT DISTINCT vendor_mask, vendors FROM molecules").fetchall()
    bad_v = [dict(r) for r in rows
             if r["vendors"] != "|".join(n for b, n in sorted(vend.items()) if r["vendor_mask"] >> b & 1)]
    check("vendor_names", not bad_v, combos=len(rows), bad=bad_v[:5])

    lib.close()
    ok = all(c["ok"] for c in checks.values())
    return {"ok": ok, "library": str(lib_path.resolve()), "elapsed_s": round(time.monotonic() - t0, 1),
            "checks": checks}
