"""S5 (step 5c): Taylor-Butina clustering, identical to rdkit.ML.Cluster.Butina.ClusterData
(reordering=False) run on every molecule, computed on unique fingerprints.

Identical-FP molecules ("twins") share a neighbour set, so a twin group always moves as a
unit. RDKit sorts points by (len(neighbours incl. self), index) descending; for a group that
is (weighted degree, max mol_idx), and the group's centroid molecule is its max-index twin.
"""

from __future__ import annotations

import logging

import numpy as np
import polars as pl
from numba import njit

from .s4_neighbors import load_pairs

VERSION = "2"
log = logging.getLogger(__name__)
CSR_RAM_LIMIT_BYTES = 12 * 1024 ** 3


@njit(cache=True)
def _fill_csr(pairs, pos, indices):
    for k in range(pairs.shape[0]):
        i = pairs[k, 0]
        j = pairs[k, 1]
        indices[pos[i]] = j
        pos[i] += 1
        indices[pos[j]] = i
        pos[j] += 1


def build_csr(shards, n: int, scratch_dir=None):
    deg = np.zeros(n, np.int64)
    for s in shards:
        if len(s):
            deg += np.bincount(s[:, 0], minlength=n)
            deg += np.bincount(s[:, 1], minlength=n)
    indptr = np.zeros(n + 1, np.int64)
    np.cumsum(deg, out=indptr[1:])
    nnz = int(indptr[-1])
    if scratch_dir is not None and nnz * 4 > CSR_RAM_LIMIT_BYTES:
        indices = np.lib.format.open_memmap(scratch_dir / "csr_indices.npy", mode="w+",
                                            dtype=np.int32, shape=(nnz,))
    else:
        indices = np.empty(nnz, np.int32)
    pos = indptr[:-1].copy()
    for s in shards:
        if len(s):
            _fill_csr(np.ascontiguousarray(s), pos, indices)
    return indptr, indices


@njit(cache=True)
def _weighted_degree(indptr, indices, mult):
    n = len(mult)
    w = np.empty(n, np.int64)
    for u in range(n):
        acc = np.int64(mult[u])
        for e in range(indptr[u], indptr[u + 1]):
            acc += mult[indices[e]]
        w[u] = acc
    return w


@njit(cache=True)
def _butina(order, indptr, indices):
    n = len(order)
    cl = np.full(n, -1, np.int64)
    seen = np.zeros(n, np.bool_)
    cent = np.empty(n, np.int64)
    k = 0
    for t in range(n):
        u = order[t]
        if seen[u]:
            continue
        seen[u] = True
        cl[u] = k
        cent[k] = u
        for e in range(indptr[u], indptr[u + 1]):
            v = indices[e]
            if not seen[v]:
                seen[v] = True
                cl[v] = k
        k += 1
    return cl, cent[:k]


@njit(cache=True)
def _certify(order, indptr, indices, cl, cent):
    """Independent O(P) check that (cl, cent) is the Butina result for this visit order.

    Returns 0 if valid, else an error code. By induction on rank: u is a centroid iff no
    centroid ranked before u is adjacent to it; otherwise u belongs to the earliest-ranked
    adjacent centroid.
    """
    n = len(order)
    rank = np.empty(n, np.int64)
    for t in range(n):
        rank[order[t]] = t
    is_cent = np.zeros(n, np.bool_)
    for k in range(len(cent)):
        is_cent[cent[k]] = True
        if k > 0 and rank[cent[k]] <= rank[cent[k - 1]]:
            return 1
    for u in range(n):
        best_rank = n
        best = -1
        for e in range(indptr[u], indptr[u + 1]):
            v = indices[e]
            if is_cent[v] and rank[v] < best_rank:
                best_rank = rank[v]
                best = v
        if is_cent[u]:
            if best_rank < rank[u]:
                return 2  # an earlier centroid would have absorbed u
            if cent[cl[u]] != u:
                return 3
        else:
            if best < 0 or best_rank > rank[u]:
                return 4  # u would have become a centroid itself
            if cent[cl[u]] != best:
                return 5
    return 0


def butina(indptr, indices, mult, maxidx):
    """Return (cluster per node, centroid node per cluster, visit order)."""
    wdeg = _weighted_degree(indptr, indices, mult)
    order = np.lexsort((maxidx, wdeg))[::-1].copy()  # wdeg desc, then maxidx desc
    cl, cent = _butina(order, indptr, indices)
    code = _certify(order, indptr, indices, cl, cent)
    if code:
        raise RuntimeError(f"S5: Butina certificate check failed (code {code})")
    return cl, cent, order


def run(ctx) -> dict:
    s3 = ctx.inputs["s3"]
    groups = pl.read_parquet(s3 / "fp_groups.parquet", columns=["fp_id", "mult", "maxidx"])
    u = groups.height
    mult = groups["mult"].to_numpy().astype(np.int64)
    maxidx = groups["maxidx"].to_numpy().astype(np.int64)
    ctx.report(0.05, "building neighbour graph")
    shards = load_pairs(ctx.inputs["s4"])
    indptr, indices = build_csr(shards, u, ctx.out)
    ctx.report(0.5, "clustering")
    cl, cent, _ = butina(indptr, indices, mult, maxidx)
    np.save(ctx.out / "fp_cluster.npy", cl.astype(np.int32))
    np.save(ctx.out / "centroid_fp.npy", cent.astype(np.int32))
    (ctx.out / "csr_indices.npy").unlink(missing_ok=True)

    size_mols = np.bincount(cl, weights=mult, minlength=len(cent)).astype(np.int64)
    size_fps = np.bincount(cl, minlength=len(cent))
    hist_edges = [1, 2, 3, 5, 10, 20, 50, 100, 1000, 10_000, 10 ** 12]
    hist = {f"{a}-{b - 1}" if b - 1 > a else str(a): int(((size_fps >= a) & (size_fps < b)).sum())
            for a, b in zip(hist_edges[:-1], hist_edges[1:])}
    summary = {"n_clusters": int(len(cent)), "n_unique_fp": u,
               "n_singleton_clusters": int((size_fps == 1).sum()),
               "largest_cluster_fps": int(size_fps.max()) if len(cent) else 0,
               "largest_cluster_molecules": int(size_mols.max()) if len(cent) else 0,
               "cluster_size_hist_unique_fp": hist}
    log.info("butina: %s clusters from %s unique FPs", f"{len(cent):,}", f"{u:,}")
    return summary
