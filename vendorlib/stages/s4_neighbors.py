"""S4 (step 5b): exact all-pairs Tanimoto >= cutoff on the GPU, over unique fingerprints.

Unique FPs are sorted by popcount. For T = c / (a + b - c) and cutoff p/q:

    T >= p/q   <=>   (p+q)*c - p*(a+b) >= 0

and T <= min(a,b)/max(a,b), so a row block only needs columns with p*b <= q*a.
Both the intersection count and the cutoff test come out of one fp16 tensor-core matmul on
augmented matrices:

    A' = [(p+q)*bits_a | a | -p | 0...]      B' = [bits_b | -p | b | 0...]
    D  = A' @ B'^T = (p+q)*c - p*a - p*b

All entries are small integers (exact in fp16), accumulation is fp32 (reduced-precision
reductions disabled), so D is exact and the sign test D >= 0 matches RDKit's float test.
Output: int32 (i, j) pairs with i < j, as fp_ids, in shards; resumable via manifest.json.
"""

from __future__ import annotations

import json
import logging
import os
import time
from pathlib import Path

import numpy as np

VERSION = "1"
log = logging.getLogger(__name__)
FLUSH_PAIRS = 64_000_000
CHECKPOINT_BLOCKS = 16


class PairBudgetExceeded(RuntimeError):
    pass


def column_end(pc: np.ndarray, r1: int, p: int, q: int) -> int:
    """Exclusive end of columns any row in a block ending at r1 can match (popcount-sorted)."""
    return int(np.searchsorted(pc, (q * int(pc[r1 - 1])) // p, side="right"))


class _GpuKernel:
    def __init__(self, nbits: int, p: int, q: int, rows: int, cols: int, device: str = "cuda"):
        import torch
        self.torch = torch
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        torch.backends.cuda.matmul.allow_tf32 = False
        self.dev = torch.device(device)
        self.nbits, self.p, self.q = nbits, p, q
        self.k = nbits + 8  # bits + 2 augmented columns, padded to a multiple of 8
        self.shifts = torch.arange(8, dtype=torch.uint8, device=self.dev)
        self.A = torch.zeros((rows, self.k), dtype=torch.float16, device=self.dev)
        self.B = torch.zeros((cols, self.k), dtype=torch.float16, device=self.dev)
        if p + q > 2048:
            raise ValueError("cutoff fraction too fine for exact fp16 arithmetic")

    def _bits(self, packed: np.ndarray):
        t = self.torch.from_numpy(np.array(packed, dtype=np.uint8, copy=True)).to(self.dev)
        return ((t.unsqueeze(-1) >> self.shifts) & 1).reshape(t.shape[0], -1)[:, : self.nbits]

    def load_rows(self, packed: np.ndarray, pc: np.ndarray):
        n = len(packed)
        A = self.A[:n]
        A[:, : self.nbits].copy_(self._bits(packed))
        A[:, : self.nbits].mul_(self.p + self.q)
        A[:, self.nbits] = self.torch.from_numpy(pc.astype(np.float32)).to(self.dev)
        A[:, self.nbits + 1] = -self.p
        return A

    def load_cols(self, packed: np.ndarray, pc: np.ndarray):
        n = len(packed)
        B = self.B[:n]
        B[:, : self.nbits].copy_(self._bits(packed))
        B[:, self.nbits] = -self.p
        B[:, self.nbits + 1] = self.torch.from_numpy(pc.astype(np.float32)).to(self.dev)
        return B

    def hits(self, A, B, r0: int, c0: int, upper: bool):
        """Return (k, 2) int64 CPU array of global (i, j) with T >= cutoff (and j > i if upper)."""
        torch = self.torch
        mask = torch.mm(A, B.T) >= 0
        if upper:
            ri = torch.arange(r0, r0 + A.shape[0], device=self.dev)
            cj = torch.arange(c0, c0 + B.shape[0], device=self.dev)
            mask &= cj[None, :] > ri[:, None]
        nz = mask.nonzero()
        if nz.numel() == 0:
            return None
        nz[:, 0] += r0
        nz[:, 1] += c0
        return nz.to(torch.int32).cpu().numpy()


def _atomic_json(path: Path, obj) -> None:
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(obj))
    os.replace(tmp, path)


def search_pairs(fp: np.ndarray, pc: np.ndarray, nbits: int, p: int, q: int, out: Path,
                 rows: int, cols: int, pair_budget: int, report=None, device: str = "cuda") -> dict:
    """Write all pairs (i < j, T >= p/q) to out/pairs-*.npy. Resumes from out/manifest.json."""
    u = len(pc)
    if u > 1 and np.any(np.diff(pc.astype(np.int64)) < 0):
        raise ValueError("fingerprints must be sorted by popcount")
    manifest_path = out / "manifest.json"
    if manifest_path.exists():
        man = json.loads(manifest_path.read_text())
        if man.get("rows") != rows or man.get("u") != u:
            raise RuntimeError("S4 manifest does not match current parameters; use --force s4")
    else:
        man = {"u": u, "rows": rows, "done_blocks": 0, "shards": [], "n_pairs": 0, "elapsed_s": 0.0}
    for f in out.glob("pairs-*.npy"):  # drop shards written after the last checkpoint
        if f.name not in man["shards"]:
            f.unlink()

    starts = list(range(0, u, rows))
    ends = [min(s + rows, u) for s in starts]
    c_ends = [column_end(pc, e, p, q) for e in ends]
    work = np.array([(e - s) * (c - s) for s, e, c in zip(starts, ends, c_ends)], dtype=np.float64)
    total_work = max(work.sum(), 1.0)
    log.info("S4: %s unique FPs, %d row blocks, %.3g pair comparisons after popcount pruning",
             f"{u:,}", len(starts), total_work)

    kernel = _GpuKernel(nbits, p, q, rows, cols, device)
    buf: list[np.ndarray] = []
    nbuf = 0
    t0 = time.monotonic()
    elapsed0 = man["elapsed_s"]

    def flush(done_blocks: int):
        nonlocal buf, nbuf
        if buf:
            name = f"pairs-{len(man['shards']):05d}.npy"
            tmp = out / (name + ".tmp")
            with open(tmp, "wb") as fh:
                np.save(fh, np.concatenate(buf))
            os.replace(tmp, out / name)
            man["shards"].append(name)
            buf, nbuf = [], 0
        man["done_blocks"] = done_blocks
        man["elapsed_s"] = elapsed0 + time.monotonic() - t0
        _atomic_json(manifest_path, man)

    b_start = man["done_blocks"]
    for b in range(b_start, len(starts)):
        r0, r1, c_end = starts[b], ends[b], c_ends[b]
        A = kernel.load_rows(fp[r0:r1], pc[r0:r1])
        for c0 in range(r0, c_end, cols):
            c1 = min(c0 + cols, c_end)
            B = kernel.load_cols(fp[c0:c1], pc[c0:c1])
            h = kernel.hits(A, B, r0, c0, upper=c0 < r1)
            if h is not None:
                buf.append(h)
                nbuf += len(h)
                man["n_pairs"] += len(h)
        if man["n_pairs"] > pair_budget:
            raise PairBudgetExceeded(
                f"S4: {man['n_pairs']:,} pairs exceeds pair_budget {pair_budget:,}")
        if nbuf >= FLUSH_PAIRS or (b + 1) % CHECKPOINT_BLOCKS == 0:
            flush(b + 1)
        if report:
            frac = work[: b + 1].sum() / total_work
            el = time.monotonic() - t0
            done_now = work[b_start: b + 1].sum()
            eta = el / max(done_now, 1) * (total_work - work[: b + 1].sum()) if el > 0 else 0
            report(frac, f"{man['n_pairs']:,} pairs; block {b + 1}/{len(starts)}; ETA {eta / 3600:.1f} h")
    flush(len(starts))
    man["complete"] = True
    _atomic_json(manifest_path, man)
    return {"n_unique_fp": u, "n_pairs": man["n_pairs"], "candidate_pairs": float(total_work),
            "elapsed_s": round(man["elapsed_s"], 1), "shards": len(man["shards"])}


def load_pairs(stage_dir: Path) -> list[np.ndarray]:
    man = json.loads((stage_dir / "manifest.json").read_text())
    return [np.load(stage_dir / s, mmap_mode="r") for s in man["shards"]]


def run(ctx) -> dict:
    pp = ctx.cfg.pipeline
    frac = pp.cutoff_fraction()
    s3 = ctx.inputs["s3"]
    fp = np.load(s3 / "fp_unique.npy", mmap_mode="r")
    pc = np.load(s3 / "pc_unique.npy")
    summary = search_pairs(fp, pc, pp.fp_bits, frac.numerator, frac.denominator, ctx.out,
                           pp.row_block, pp.col_block, pp.pair_budget, ctx.report)
    summary["cutoff"] = f"{frac.numerator}/{frac.denominator}"
    return summary


def estimate(fp: np.ndarray, pc: np.ndarray, nbits: int, p: int, q: int, rows: int, cols: int,
             sample: int = 20000, seed: int = 0, device: str = "cuda") -> dict:
    """Sample rows, count their exact neighbors over all U, and time the kernel."""
    u = len(pc)
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(u, size=min(sample, u), replace=False))
    kernel = _GpuKernel(nbits, p, q, min(rows, len(idx)), cols, device)
    torch = kernel.torch
    deg = np.zeros(len(idx), np.int64)
    t_tiles, n_pairs_timed = 0.0, 0.0
    for s in range(0, len(idx), rows):
        sel = idx[s:s + rows]
        lo = int(np.searchsorted(pc, -(-p * int(pc[sel[0]]) // q), side="left"))
        hi = int(np.searchsorted(pc, (q * int(pc[sel[-1]])) // p, side="right"))
        A = kernel.load_rows(fp[sel], pc[sel])
        acc = torch.zeros(len(sel), dtype=torch.int64, device=kernel.dev)
        for c0 in range(lo, hi, cols):
            c1 = min(c0 + cols, hi)
            B = kernel.load_cols(fp[c0:c1], pc[c0:c1])
            torch.cuda.synchronize()
            t = time.monotonic()
            mask = torch.mm(A, B.T) >= 0
            acc += torch.count_nonzero(mask, dim=1)
            del mask
            torch.cuda.synchronize()
            t_tiles += time.monotonic() - t
            n_pairs_timed += len(sel) * (c1 - c0)
        # remove self-matches (sampled rows are themselves in [lo, hi))
        deg[s:s + len(sel)] = acc.cpu().numpy() - 1
    starts = range(0, u, rows)
    work = sum((min(s + rows, u) - s) * (column_end(pc, min(s + rows, u), p, q) - s) for s in starts)
    rate = n_pairs_timed / max(t_tiles, 1e-9)
    mean_deg = float(deg.mean()) if len(deg) else 0.0
    return {
        "n_unique_fp": u, "sample": len(idx),
        "mean_degree": mean_deg, "p99_degree": float(np.percentile(deg, 99)) if len(deg) else 0,
        "max_degree_in_sample": int(deg.max()) if len(deg) else 0,
        "frac_isolated": float((deg == 0).mean()) if len(deg) else 0,
        "est_pairs": int(mean_deg * u / 2),
        "candidate_pairs": float(work),
        "pruned_fraction": float(work / max(u * (u - 1) / 2, 1)),
        "pairs_per_s": rate,
        "est_hours": float(work / rate / 3600 * 1.15),
    }
