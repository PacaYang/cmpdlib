"""Streaming readers for vendor files and the worker functions that standardize them.

SDF: the main process reads large byte blocks cut at record boundaries (a line that
starts with "$$$$", same rule as RDKit's SDMolSupplier); workers split and parse.
Tables (.smi/.tsv/.csv, optionally gzipped): the main process ships line chunks.
"""

from __future__ import annotations

import gzip
import io
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

from .chem import StandardizeError, Standardizer
from .config import VendorSpec

_DOLLARS = b"$$$$"
_M_END = re.compile(rb"(?m)^M  END[^\n]*")
MAX_INPUT_CHARS = 500


# ---------------------------------------------------------------------------
# Worker side
# ---------------------------------------------------------------------------

_STD: Standardizer | None = None


def init_worker(salts_file: str | None) -> None:
    global _STD
    _STD = Standardizer(salts_file)


def _std() -> Standardizer:
    global _STD
    if _STD is None:  # used in-process (tests, preview)
        _STD = Standardizer()
    return _STD


@dataclass
class ChunkResult:
    file: str
    n_records: int = 0
    smiles: list[str] = field(default_factory=list)
    actions: bytearray = field(default_factory=bytearray)
    rejects: list[tuple[str, str, str]] = field(default_factory=list)  # (locator, input, reason)
    progress_bytes: int = 0


def _delimiters(buf: bytes) -> Iterator[tuple[int, int]]:
    """(start, end) of every complete delimiter line ("$$$$..." + newline) at a line start."""
    pos = 0
    while True:
        i = buf.find(_DOLLARS, pos)
        if i < 0:
            return
        j = buf.find(b"\n", i)
        if j < 0:
            return
        if i == 0 or buf[i - 1] == 0x0A:
            yield i, j + 1
        pos = j + 1


def split_sdf_records(block: bytes) -> Iterator[tuple[int, bytes]]:
    """Yield (offset_in_block, record_bytes) for non-blank records in a block."""
    pos = 0
    for start, end in _delimiters(block):
        rec = block[pos:start]
        if rec.strip():
            yield pos, rec
        pos = end
    rec = block[pos:]
    if rec.strip():  # last record of the file without a trailing $$$$
        yield pos, rec


def parse_sdf_block(task: tuple[str, int, bytes]) -> ChunkResult:
    path, base, block = task
    std = _std()
    res = ChunkResult(file=path, progress_bytes=len(block))
    for off, rec in split_sdf_records(block):
        res.n_records += 1
        locator = f"byte:{base + off}"
        m = _M_END.search(rec)
        if m is None:
            res.rejects.append((locator, rec[:MAX_INPUT_CHARS].decode("latin-1"), "no_molblock"))
            continue
        molblock = rec[:m.end()].decode("latin-1")
        try:
            smi, action = std.from_molblock(molblock)
        except StandardizeError as e:
            res.rejects.append((locator, molblock[:MAX_INPUT_CHARS], e.reason))
            continue
        res.smiles.append(smi)
        res.actions.append(action)
    return res


def parse_table_chunk(task: tuple[str, int, list[str], int, str, int]) -> ChunkResult:
    path, first_line, lines, col, delim, nbytes = task
    std = _std()
    res = ChunkResult(file=path, progress_bytes=nbytes)
    for k, line in enumerate(lines):
        line = line.rstrip("\r\n")
        if not line.strip():
            continue
        res.n_records += 1
        locator = f"line:{first_line + k}"
        parts = line.split(delim)
        smi = parts[col].strip() if col < len(parts) else ""
        if not smi:
            res.rejects.append((locator, line[:MAX_INPUT_CHARS], "missing_smiles"))
            continue
        try:
            out, action = std.from_smiles(smi)
        except StandardizeError as e:
            res.rejects.append((locator, smi[:MAX_INPUT_CHARS], e.reason))
            continue
        res.smiles.append(out)
        res.actions.append(action)
    return res


# ---------------------------------------------------------------------------
# Main-process task generators
# ---------------------------------------------------------------------------

class _CountingReader(io.RawIOBase):
    """Wraps a binary file and counts compressed bytes consumed (for progress on .gz)."""

    def __init__(self, fh):
        self.fh, self.consumed = fh, 0

    def readable(self):
        return True

    def readinto(self, b):
        n = self.fh.readinto(b)
        self.consumed += n or 0
        return n

    def close(self):
        self.fh.close()
        super().close()


def _open_binary(path: Path):
    raw = _CountingReader(open(path, "rb"))
    stream = gzip.GzipFile(fileobj=raw) if path.suffix == ".gz" else io.BufferedReader(raw)
    return raw, stream


def _last_record_end(buf: bytes) -> int:
    """Position just after the last complete delimiter line in buf, or -1."""
    end = len(buf)
    while True:
        i = buf.rfind(_DOLLARS, 0, end)
        if i < 0:
            return -1
        if i == 0 or buf[i - 1] == 0x0A:
            j = buf.find(b"\n", i)
            if j >= 0:
                return j + 1
        end = i


def iter_sdf_tasks(path: Path, block_bytes: int, limit: int | None = None
                   ) -> Iterator[tuple[tuple[str, int, bytes], int]]:
    """Yield ((path, base_offset, block), compressed_bytes_consumed). Stops after `limit` records."""
    raw, stream = _open_binary(path)
    remaining = limit
    with raw, stream:
        carry, base = b"", 0
        while True:
            chunk = stream.read(block_bytes)
            buf = carry + chunk
            if not chunk:
                block, carry = buf, b""
            else:
                cut = _last_record_end(buf)
                if cut < 0:
                    carry = buf
                    continue
                block, carry = buf[:cut], buf[cut:]
            if remaining is not None:
                n = 0
                for off, rec in split_sdf_records(block):
                    n += 1
                    if n == remaining:
                        nxt = next(_delimiters(block[off:]), None)
                        block = block[:off + nxt[1]] if nxt else block
                        break
                remaining -= n
            if block.strip():
                yield (str(path), base, block), raw.consumed
            base += len(block)
            if not chunk or (remaining is not None and remaining <= 0):
                return


def table_column_index(header_line: str | None, spec: VendorSpec) -> int:
    col = spec.smiles_column
    if isinstance(col, int):
        return col
    if col.isdigit():
        return int(col)
    if header_line is None:
        raise ValueError(f"{spec.name}: smiles_column {col!r} is a name but header is false")
    names = [c.strip() for c in header_line.rstrip("\r\n").split(spec.delimiter)]
    if col not in names:
        raise ValueError(f"{spec.name}: column {col!r} not in header {names}")
    return names.index(col)


def iter_table_tasks(path: Path, spec: VendorSpec, chunk_lines: int, limit: int | None = None
                     ) -> Iterator[tuple[tuple, int]]:
    """Yield ((path, first_line_no, lines, col, delimiter, nbytes), compressed_bytes_consumed)."""
    raw, stream = _open_binary(path)
    text = io.TextIOWrapper(stream, encoding="utf-8", errors="replace", newline="")
    with raw, text:
        lineno = 0
        header = None
        if spec.header:
            header = text.readline()
            lineno = 1
        col = table_column_index(header, spec)
        buf: list[str] = []
        first = lineno + 1
        nrec = 0
        last_pos = raw.consumed
        for line in text:
            lineno += 1
            buf.append(line)
            if line.strip():
                nrec += 1
            stop = limit is not None and nrec >= limit
            if len(buf) >= chunk_lines or stop:
                yield (str(path), first, buf, col, spec.delimiter, raw.consumed - last_pos), raw.consumed
                last_pos = raw.consumed
                buf, first = [], lineno + 1
                if stop:
                    return
        if buf:
            yield (str(path), first, buf, col, spec.delimiter, raw.consumed - last_pos), raw.consumed


def preview(path: Path, spec: VendorSpec, n: int = 20, salts_file: str | None = None) -> list[dict]:
    """Parse the first n records of one file in-process; used by the API to check a vendor spec."""
    global _STD
    _STD = Standardizer(salts_file)
    out: list[dict] = []
    if spec.format == "sdf":
        for (p, base, block), _ in iter_sdf_tasks(path, 1 << 20, limit=n):
            res = parse_sdf_block((p, base, block))
            out.extend({"smiles": s} for s in res.smiles)
            out.extend({"locator": loc, "input": inp, "reject": reason} for loc, inp, reason in res.rejects)
    else:
        for task, _ in iter_table_tasks(path, spec, n, limit=n):
            res = parse_table_chunk(task)
            out.extend({"smiles": s} for s in res.smiles)
            out.extend({"locator": loc, "input": inp, "reject": reason} for loc, inp, reason in res.rejects)
    return out[:n]
