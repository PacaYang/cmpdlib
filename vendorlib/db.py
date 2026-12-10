"""Library SQLite schema and read-only queries (shared by the export stage and the API)."""

from __future__ import annotations

import json
import sqlite3
import threading
from pathlib import Path
from typing import Iterator

import numpy as np

# Use the mw/logp index only if fewer rows than this fall in the range (estimated from a sample).
INDEX_RANGE_MAX_ROWS = 20_000
RANGE_SAMPLE = 20_000

BASE_COLUMNS = [
    ("id", "INTEGER PRIMARY KEY"),
    ("smiles", "TEXT NOT NULL UNIQUE"),
    ("vendors", "TEXT NOT NULL"),
    ("vendor_mask", "INTEGER NOT NULL"),
    ("n_vendors", "INTEGER NOT NULL"),
    ("cluster_id", "INTEGER NOT NULL"),
    ("is_centroid", "INTEGER NOT NULL"),
    ("n_merged", "INTEGER NOT NULL"),
    ("merged_smiles", "TEXT"),
]

OTHER_TABLES = """
CREATE TABLE build_info (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE vendors (vendor_id INTEGER PRIMARY KEY, bit INTEGER UNIQUE NOT NULL, name TEXT UNIQUE NOT NULL,
                      files TEXT, n_records INTEGER, n_valid INTEGER, n_unique INTEGER, n_final INTEGER);
CREATE TABLE merged_members (smiles TEXT PRIMARY KEY, mol_id INTEGER NOT NULL REFERENCES molecules(id),
                             vendors TEXT NOT NULL, vendor_mask INTEGER NOT NULL);
CREATE TABLE clusters (cluster_id INTEGER PRIMARY KEY, centroid_id INTEGER NOT NULL REFERENCES molecules(id),
                       n_molecules INTEGER NOT NULL, n_before_collapse INTEGER NOT NULL);
CREATE TABLE filter_defs (name TEXT PRIMARY KEY, kind TEXT NOT NULL, definition TEXT, n_flagged INTEGER);
CREATE TABLE stats (key TEXT PRIMARY KEY, value TEXT);
"""

INDEXES = """
CREATE INDEX idx_molecules_cluster ON molecules(cluster_id);
CREATE INDEX idx_molecules_mw ON molecules(mw);
CREATE INDEX idx_molecules_logp ON molecules(logp);
CREATE INDEX idx_merged_mol ON merged_members(mol_id);
"""


def create_schema(conn: sqlite3.Connection, prop_columns: list[tuple[str, str]]) -> list[str]:
    cols = BASE_COLUMNS + prop_columns
    conn.execute("CREATE TABLE molecules (" + ", ".join(f"{c} {t}" for c, t in cols) + ")")
    conn.executescript(OTHER_TABLES)
    return [c for c, _ in cols]


class Library:
    """Read-only access to a built library DB. Safe to share between threads (the API does)."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        if not self.path.exists():
            raise FileNotFoundError(str(path))
        self._local = threading.local()
        self._lock = threading.Lock()
        self._conns: list[sqlite3.Connection] = []
        self._closed = False
        self.columns = [r[1] for r in self.conn.execute("PRAGMA table_info(molecules)")]
        self.flag_defs = {r["name"]: r["kind"] for r in self.conn.execute("SELECT name, kind FROM filter_defs")}
        self.vendor_bits = {r["name"]: r["bit"] for r in self.conn.execute("SELECT name, bit FROM vendors")}
        self._sample = None
        self._sample_total = 0
        self._sample_lock = threading.Lock()

    @property
    def conn(self) -> sqlite3.Connection:
        """This thread's connection. One shared connection is not safe: concurrent requests
        interleave their statements on it and read each other's rows."""
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = self.connect()
            with self._lock:
                if self._closed:
                    conn.close()
                    raise sqlite3.ProgrammingError("Cannot operate on a closed database.")
                self._conns.append(conn)
            self._local.conn = conn
        return conn

    def close(self):
        with self._lock:
            self._closed = True
            conns, self._conns = self._conns, []
        for conn in conns:
            conn.close()

    def build_info(self) -> dict:
        return {r["key"]: _maybe_json(r["value"]) for r in self.conn.execute("SELECT key, value FROM build_info")}

    def stats(self) -> dict:
        return {r["key"]: _maybe_json(r["value"]) for r in self.conn.execute("SELECT key, value FROM stats")}

    def vendors(self) -> list[dict]:
        rows = [dict(r) for r in self.conn.execute("SELECT * FROM vendors ORDER BY bit")]
        for r in rows:
            r["files"] = _maybe_json(r["files"])
        return rows

    def filters(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT * FROM filter_defs ORDER BY kind, name")]

    def vendor_mask(self, names: list[str]) -> int:
        mask = 0
        for n in names:
            if n not in self.vendor_bits:
                raise KeyError(f"unknown vendor {n!r}")
            mask |= 1 << self.vendor_bits[n]
        return mask

    def connect(self) -> sqlite3.Connection:
        """A separate read-only connection for long scans (count, export, SMARTS jobs).

        check_same_thread=False because streaming responses fetch from threadpool threads.
        """
        conn = sqlite3.connect(f"file:{self.path}?mode=ro", uri=True, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        return conn

    def where(self, *, vendors: list[str] | None = None, vendor_mode: str = "any",
              mw_min: float | None = None, mw_max: float | None = None,
              logp_min: float | None = None, logp_max: float | None = None,
              exclude: list[str] | None = None, require: list[str] | None = None,
              centroids_only: bool = False, cluster_id: int | None = None) -> tuple[list[str], list]:
        """SQL conditions and bound args for a molecule filter (shared by paging, count and export)."""
        where, args = [], []
        if vendors:
            mask = self.vendor_mask(vendors)
            if vendor_mode == "any":      # sold by at least one of the vendors
                where.append("(vendor_mask & ?) != 0")
                args.append(mask)
            elif vendor_mode == "all":    # sold by every listed vendor
                where.append("(vendor_mask & ?) = ?")
                args += [mask, mask]
            elif vendor_mode == "only":   # sold by no vendor outside the list
                where.append("(vendor_mask & ~?) = 0")
                args.append(mask)
            else:
                raise ValueError("vendor_mode must be any, all or only")
        ranges = {"mw": (mw_min, mw_max), "logp": (logp_min, logp_max)}
        index_col = self._range_index(ranges)
        for col, (lo, hi) in ranges.items():
            # unary + stops SQLite from using that column's index (see _range_index)
            expr = col if col == index_col else f"+{col}"
            for op, val in ((">=", lo), ("<=", hi)):
                if val is not None:
                    where.append(f"{expr} {op} ?")
                    args.append(val)
        for name in exclude or []:
            where.append(f"{self._flag_column(name)} = 0")
        for name in require or []:
            where.append(f"{self._flag_column(name)} > 0")
        if centroids_only:
            where.append("is_centroid = 1")
        if cluster_id is not None:
            where.append("cluster_id = ?")
            args.append(cluster_id)
        return where, args

    def query_molecules(self, *, after_id: int = 0, limit: int = 100, **filters) -> list[dict]:
        where, args = self.where(**filters)
        sql = f"SELECT * FROM molecules WHERE {' AND '.join(['id > ?'] + where)} ORDER BY id LIMIT ?"
        return [dict(r) for r in self.conn.execute(sql, [after_id, *args, limit])]

    def count(self, conn: sqlite3.Connection | None = None, **filters) -> dict:
        where, args = self.where(**filters)
        sql = "SELECT count(*), coalesce(sum(is_centroid), 0) FROM molecules"
        if where:
            sql += " WHERE " + " AND ".join(where)
        n, n_centroids = (conn or self.conn).execute(sql, args).fetchone()
        return {"n": n, "n_centroids": n_centroids}

    def iter_rows(self, conn: sqlite3.Connection, columns: list[str], chunk: int = 10_000,
                  **filters) -> Iterator[list[sqlite3.Row]]:
        """Yield matching rows in id order, `chunk` at a time (keyset paging, so memory stays flat)."""
        for c in columns:
            if c not in self.columns:
                raise KeyError(f"unknown column {c!r}")
        if "id" not in columns:
            columns = ["id", *columns]
        where, args = self.where(**filters)
        sql = (f"SELECT {', '.join(columns)} FROM molecules WHERE {' AND '.join(['id > ?'] + where)}"
               " ORDER BY id LIMIT ?")
        after = 0
        while True:
            rows = conn.execute(sql, [after, *args, chunk]).fetchall()
            if not rows:
                return
            yield rows
            after = rows[-1]["id"]

    def rows_by_ids(self, ids, conn: sqlite3.Connection | None = None,
                    columns: list[str] | None = None) -> list[dict]:
        """Rows for the given ids, in id order."""
        cols = ", ".join(columns) if columns else "*"
        ids = [int(i) for i in ids]
        out: list[dict] = []
        for s in range(0, len(ids), 900):  # stay under SQLite's bound-parameter limit
            part = ids[s:s + 900]
            out += [dict(r) for r in (conn or self.conn).execute(
                f"SELECT {cols} FROM molecules WHERE id IN ({','.join('?' * len(part))}) ORDER BY id", part)]
        return out

    def _range_index(self, ranges: dict[str, tuple]) -> str | None:
        """Pick the mw/logp index only when its range is narrow.

        Pages are ORDER BY id LIMIT n. A narrow range is fastest through its index; a broad
        one is fastest as an id-order scan that stops after n hits, because through the index
        SQLite must sort every row in the range first (minutes for millions of rows).
        """
        active = {c: r for c, r in ranges.items() if r[0] is not None or r[1] is not None}
        if not active:
            return None
        sample, total = self._value_sample()
        if len(sample) == 0:
            return None
        est = {}
        for col, (lo, hi) in active.items():
            v = sample[col]
            hit = np.ones(len(v), bool)
            if lo is not None:
                hit &= v >= lo
            if hi is not None:
                hit &= v <= hi
            est[col] = hit.mean() * total
        col = min(est, key=est.get)
        return col if est[col] <= INDEX_RANGE_MAX_ROWS else None

    def _value_sample(self):
        with self._sample_lock:  # built once; concurrent first requests wait for it
            if self._sample is None:
                total = self.conn.execute("SELECT COUNT(*) FROM molecules").fetchone()[0]
                max_id = self.conn.execute("SELECT MAX(id) FROM molecules").fetchone()[0] or 0
                rng = np.random.default_rng(0)
                ids = rng.choice(np.arange(1, max_id + 1), size=min(RANGE_SAMPLE, max_id), replace=False)
                rows = self.conn.execute(
                    "SELECT mw, logp FROM molecules WHERE id IN (SELECT value FROM json_each(?))",
                    (json.dumps(ids.tolist()),)).fetchall()
                self._sample_total = total
                self._sample = {"mw": np.array([r[0] for r in rows], float),
                                "logp": np.array([r[1] for r in rows], float)}
            return self._sample, self._sample_total

    def _flag_column(self, name: str) -> str:
        # Column names cannot be bound as parameters; only whitelisted names reach the SQL.
        if name not in self.flag_defs or name not in self.columns:
            raise KeyError(f"unknown filter {name!r}")
        return name

    def get_molecule(self, mol_id: int) -> dict | None:
        row = self.conn.execute("SELECT * FROM molecules WHERE id = ?", (mol_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["merged_members"] = [dict(r) for r in self.conn.execute(
            "SELECT smiles, vendors FROM merged_members WHERE mol_id = ? ORDER BY smiles", (mol_id,))]
        return out

    def get_cluster(self, cluster_id: int, limit: int = 1000) -> dict | None:
        row = self.conn.execute("SELECT * FROM clusters WHERE cluster_id = ?", (cluster_id,)).fetchone()
        if row is None:
            return None
        out = dict(row)
        out["members"] = [dict(r) for r in self.conn.execute(
            "SELECT * FROM molecules WHERE cluster_id = ? ORDER BY id LIMIT ?", (cluster_id, limit))]
        return out

    def lookup(self, smiles: str) -> dict | None:
        """Find a standardized SMILES as a library molecule or as a merged member."""
        row = self.conn.execute("SELECT id FROM molecules WHERE smiles = ?", (smiles,)).fetchone()
        if row is not None:
            return {"match": "molecule", "molecule": self.get_molecule(row["id"])}
        row = self.conn.execute("SELECT mol_id, vendors FROM merged_members WHERE smiles = ?",
                                (smiles,)).fetchone()
        if row is not None:
            return {"match": "merged_member", "member_vendors": row["vendors"],
                    "molecule": self.get_molecule(row["mol_id"])}
        return None


def _maybe_json(value):
    if value is None:
        return None
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return value
