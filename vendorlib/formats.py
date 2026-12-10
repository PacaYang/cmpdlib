"""Detect the format of an uploaded vendor file and convert it into a form S1 ingest reads.

Detection looks at content, not file names: gzip, zip and xlsx by magic bytes, SDF by molfile
markers, and for tables the delimiter, header row and SMILES column by parsing cells with RDKit.

Conversion does no chemistry; S1 standardizes every record later, in parallel:
- SDF (plain or gzip) is hard-linked into canonical/ under a name whose suffix matches its
  content (S1 picks gzip by the .gz suffix).
- Tables (SMILES, CSV/TSV, XLSX) are rewritten as gzipped TSV with the header
  `smiles<TAB>source`; source is the original row ("line 17", "Sheet1!17").
"""

from __future__ import annotations

import codecs
import csv
import gzip
import io
import os
import re
import shutil
import zipfile
import zlib
from collections import Counter
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator

from rdkit import Chem

from .chem import ACTION_NAMES, StandardizeError, Standardizer
from .readers import _M_END, _CountingReader, iter_sdf_tasks, split_sdf_records

SAMPLE_BYTES = 1 << 20      # decompressed bytes read for detection
SAMPLE_LINES = 2000
SAMPLE_ROWS = 200           # data rows whose cells are parsed with RDKit
MAX_COLUMNS = 50
MIN_SMILES_RATE = 0.5
REVIEW_RECORDS = 1000
REVIEW_ROWS = 20
REVIEW_REJECT_EXAMPLES = 10
REJECT_WARN = 0.2
MAX_ZIP_MEMBERS = 200
XLSX_MAX_UNCOMPRESSED = 4 * 1024 ** 3

DELIMITERS = {"tab": "\t", "comma": ",", "semicolon": ";", "pipe": "|", "whitespace": None}
# Delimiter a file extension suggests; only breaks ties between equally good candidates.
EXT_DELIMITER = {".csv": "comma", ".tsv": "tab", ".tab": "tab", ".txt": "tab",
                 ".smi": "whitespace", ".smiles": "whitespace", ".cxsmiles": "whitespace"}
# Final tie-break; pipe last because CXSMILES extensions contain it.
DELIMITER_PRIORITY = ["tab", "comma", "semicolon", "whitespace", "pipe"]
HEADER_NAMES = {"smiles", "smi", "canonical_smiles", "isomeric_smiles", "smiles_string",
                "structure", "mol", "molecule"}
KNOWN_EXTS = (".gz", ".zip", ".sdf", ".sd", ".mol", ".smi", ".smiles", ".cxsmiles", ".csv",
              ".tsv", ".tab", ".txt", ".xlsx")

# A SMILES cell has no whitespace, commas or semicolons, except inside a trailing CXSMILES
# extension. Needed because RDKit reads text after a space as the molecule name, so a whole
# tab-separated line (the single "column" a wrong delimiter produces) would still parse.
_SMILES_CELL = re.compile(r'^[^\s,;|"]+(?:[ \t]+\|[^|]*\|)?$')
_CLEAN = re.compile(r"[\t\r\n]+")


class FormatError(ValueError):
    """The file can't be used as-is; the message is shown to the user. `detection` holds what
    was found so far (e.g. the columns of a table without a SMILES column), so the user can
    choose settings by hand."""

    def __init__(self, message: str, detection: dict | None = None):
        super().__init__(message)
        self.detection = detection


# ---------------------------------------------------------------------------
# Names and containers
# ---------------------------------------------------------------------------

def safe_filename(name: str) -> str:
    """Base name reduced to [A-Za-z0-9._-]; never empty, never hidden, at most 120 chars."""
    base = PurePosixPath(name.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).lstrip(".")
    return base[-120:] or "file"


def unique_name(name: str, taken: set[str]) -> str:
    stem, dot, ext = name.partition(".")
    out, k = name, 1
    while out in taken:
        out = f"{stem}_{k}{dot}{ext}"
        k += 1
    taken.add(out)
    return out


def file_stem(name: str) -> str:
    """Name without known data/compression extensions: 'iissc-001.txt.gz' -> 'iissc-001'."""
    while True:
        low = name.lower()
        for ext in KNOWN_EXTS:
            if low.endswith(ext) and len(name) > len(ext):
                name = name[: -len(ext)]
                break
        else:
            return name or "file"


def _ext(name: str) -> str:
    low = name.lower()
    if low.endswith(".gz"):
        low = low[:-3]
    return os.path.splitext(low)[1]


def sniff_container(path: Path) -> str:
    """'plain', 'gzip', 'zip' or 'xlsx'; FormatError for formats we don't read."""
    with open(path, "rb") as fh:
        head = fh.read(512)
    if not head:
        raise FormatError("the file is empty")
    if head.startswith(b"\x1f\x8b"):
        try:
            with gzip.open(path, "rb") as g:
                inner = g.read(512)
        except (OSError, EOFError, zlib.error) as e:
            raise FormatError(f"damaged gzip file ({e})") from None
        if inner[257:262] == b"ustar":
            raise FormatError("tar archives are not supported; extract the files and upload them")
        if inner.startswith(b"PK\x03\x04"):
            raise FormatError("a zip inside gzip is not supported")
        return "gzip"
    if head.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        try:
            with zipfile.ZipFile(path) as z:
                names = set(z.namelist())
        except zipfile.BadZipFile:
            raise FormatError("damaged zip archive") from None
        return "xlsx" if "xl/workbook.xml" in names else "zip"
    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        raise FormatError("legacy Excel .xls is not supported; save the sheet as .xlsx or CSV")
    if head[:3] == b"BZh" and head[4:10] == b"1AY&SY":
        raise FormatError("bzip2 is not supported; use gzip or zip")
    if head.startswith(b"7z\xbc\xaf\x27\x1c"):
        raise FormatError("7z is not supported; use gzip or zip")
    if head.startswith(b"\xfd7zXZ\x00"):
        raise FormatError("xz is not supported; use gzip or zip")
    if head[257:262] == b"ustar":
        raise FormatError("tar archives are not supported; extract the files and upload them")
    return "plain"


def _junk_member(name: str) -> bool:
    base = PurePosixPath(name).name
    return name.startswith("__MACOSX/") or base.startswith(".") or base in ("Thumbs.db", "desktop.ini")


def expand_zip(path: Path, dest: Path, max_bytes: int, taken: set[str]) -> list[Path]:
    """Extract a zip's files into dest (flat, sanitized names). Members are streamed and the
    total size is counted while extracting, so the header sizes can't be used to lie."""
    out: list[Path] = []
    with zipfile.ZipFile(path) as z:
        members = [i for i in z.infolist() if not i.is_dir() and not _junk_member(i.filename)]
        if not members:
            raise FormatError(f"{path.name}: the zip archive has no files")
        if len(members) > MAX_ZIP_MEMBERS:
            raise FormatError(f"{path.name}: more than {MAX_ZIP_MEMBERS} files in the zip archive")
        total = 0
        for info in members:
            if info.flag_bits & 0x1:
                raise FormatError(f"{path.name}: encrypted zip members are not supported")
            target = dest / unique_name(safe_filename(info.filename), taken)
            tmp = target.with_name(target.name + ".part")
            try:
                with z.open(info) as src, open(tmp, "wb") as dst:
                    while chunk := src.read(1 << 20):
                        total += len(chunk)
                        if total > max_bytes:
                            raise FormatError(f"{path.name}: extracted size exceeds the upload limit")
                        dst.write(chunk)
                os.replace(tmp, target)
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
            out.append(target)
    return out


def _open_bytes(path: Path, container: str):
    raw = _CountingReader(open(path, "rb"))
    stream = gzip.GzipFile(fileobj=raw) if container == "gzip" else io.BufferedReader(raw)
    return raw, stream


# ---------------------------------------------------------------------------
# Detection
# ---------------------------------------------------------------------------

def _decode_sample(data: bytes, complete: bool) -> tuple[str, str]:
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        text = data[: len(data) // 2 * 2].decode("utf-16", errors="ignore")
        return "utf-16", text
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return enc, codecs.getincrementaldecoder(enc)().decode(data, final=complete)
        except UnicodeDecodeError:
            continue
    return "latin-1", data.decode("latin-1")


def _looks_like_sdf(lines: list[str]) -> bool:
    for i, line in enumerate(lines):
        if line.startswith(("M  END", "$$$$")):
            return True
        if i < 10 and line.rstrip().endswith(("V2000", "V3000")):
            return True
    return False


def _split_ws(line: str) -> list[str]:
    """Whitespace split that keeps a CXSMILES extension (`|...|`) with the token before it."""
    toks = line.split()
    out: list[str] = []
    i = 0
    while i < len(toks):
        t = toks[i]
        if out and t.startswith("|"):
            j = i
            while j + 1 < len(toks) and not (toks[j].endswith("|") and (j > i or len(toks[j]) > 1)):
                j += 1
            out[-1] += " " + " ".join(toks[i:j + 1])
            i = j + 1
            continue
        out.append(t)
        i += 1
    return out


def _split_rows(lines: list[str], delim: str) -> list[list[str]] | None:
    """Non-blank rows of the sample, or None if this delimiter can't parse it."""
    rows: list[list[str]] = []
    if delim == "whitespace":
        rows = [_split_ws(line) for line in lines if line.strip()]
    else:
        try:
            for row in csv.reader(lines, delimiter=DELIMITERS[delim]):
                if any(c.strip() for c in row):
                    rows.append([c.strip() for c in row])
        except csv.Error:
            return None
    return rows


def _is_smiles(cell: str, cache: dict[str, bool]) -> bool:
    """Parses as SMILES with at least 2 atoms (so Y/N or element-symbol columns don't count)."""
    if not cell or len(cell) > 2000 or not _SMILES_CELL.match(cell):
        return False
    hit = cache.get(cell)
    if hit is None:
        mol = Chem.MolFromSmiles(cell)
        hit = cache[cell] = mol is not None and mol.GetNumAtoms() >= 2
    return hit


def _column_index(value, names: list[str] | None, ncols: int) -> int:
    if isinstance(value, bool):
        raise FormatError("smiles_column must be a column index or a header name")
    if isinstance(value, int) or (isinstance(value, str) and value.isdigit()):
        idx = int(value)
        if not 0 <= idx < max(ncols, 1):
            raise FormatError(f"column index {idx} is out of range (the file has {ncols} columns)")
        return idx
    if names is None:
        raise FormatError(f"column {value!r} is a name, but the file has no header row")
    lower = [n.lower() for n in names]
    if value.strip().lower() not in lower:
        raise FormatError(f"column {value!r} is not in the header {names}")
    return lower.index(value.strip().lower())


def _analyze(rows: list[list[str]], cache: dict, overrides: dict) -> dict:
    """Header row and SMILES column of a table sample (rows are lists of stripped cells)."""
    if not rows:
        raise FormatError("the file has no data rows")
    ncols = min(max(len(r) for r in rows[: SAMPLE_ROWS + 1]), MAX_COLUMNS)
    data = rows[1: SAMPLE_ROWS + 1] if len(rows) > 1 else rows
    parsed, length = [0] * ncols, [0] * ncols
    for r in data:
        for j in range(min(ncols, len(r))):
            if _is_smiles(r[j], cache):
                parsed[j] += 1
                length[j] += len(r[j])
    # ties (e.g. a SMILES column next to a short-code column) go to the longer strings
    best = max(range(ncols), key=lambda j: (parsed[j], length[j], -j))
    row0 = rows[0]
    lower = [c.lower() for c in row0]
    if "header" in overrides:
        header = bool(overrides["header"])
    elif len(rows) > 1:
        named = any(n in HEADER_NAMES or "smiles" in n for n in lower)
        cell = row0[best] if best < len(row0) else ""
        # a failed first row that looks like chemistry is a bad record, not a header
        looks_like_data = _is_smiles(cell, cache) or bool(re.search(r"[()\[\]=#@]", cell))
        header = named or (parsed[best] >= MIN_SMILES_RATE * len(data) and not looks_like_data)
    else:
        header = False
    names = list(row0) + [f"column {j + 1}" for j in range(len(row0), ncols)] if header else None
    if overrides.get("smiles_column") is not None:
        col = _column_index(overrides["smiles_column"], names, ncols)
    else:
        col = None
        if header:
            for pred in (lambda n: n == "smiles", lambda n: "smiles" in n, lambda n: n in HEADER_NAMES):
                cands = [j for j, n in enumerate(lower[:ncols])
                         if pred(n) and parsed[j] >= MIN_SMILES_RATE * len(data)]
                if cands:
                    col = max(cands, key=lambda j: (parsed[j], -j))
                    break
        if col is None:
            col = best
    data_rows = rows[1:] if header else rows
    # Row 0 counts when it is data: a delimiter that turns a real first record into a fake
    # header ("CCO x" read with tab) must lose to one that reads it as SMILES.
    row0_data = not header and col < len(row0) and _is_smiles(row0[col], cache)
    return {
        "header": header, "smiles_column": col, "n_columns": ncols,
        "n_parsed_all": parsed[col] + int(row0_data) if col < ncols else 0,
        "columns": names[:ncols] if names else [f"column {j + 1}" for j in range(ncols)],
        "column_rates": [round(p / len(data), 3) for p in parsed],
        "parsed": parsed[col] if col < ncols else 0, "n_sample": len(data),
        "sample": [[c[:80] for c in r[:12]] for r in data_rows[:5]],
    }


def _check_rate(a: dict, overrides: dict, warnings: list[str]) -> None:
    rate = a["parsed"] / max(a["n_sample"], 1)
    if rate >= MIN_SMILES_RATE:
        return
    if overrides.get("smiles_column") is not None:
        warnings.append(f"only {rate:.0%} of sampled cells in the chosen column parse as SMILES")
        return
    raise FormatError("no SMILES column found: the best column parses for only "
                      f"{rate:.0%} of {a['n_sample']} sampled rows")


def validate_overrides(o: dict | None) -> dict:
    o = dict(o or {})
    unknown = set(o) - {"delimiter", "header", "smiles_column", "sheet"}
    if unknown:
        raise FormatError(f"unknown override(s): {sorted(unknown)}")
    if "delimiter" in o and o["delimiter"] not in DELIMITERS:
        raise FormatError(f"delimiter must be one of {list(DELIMITERS)}")
    return {k: v for k, v in o.items() if v is not None}


def detect(path: Path, overrides: dict | None = None) -> dict:
    """Describe one raw file: container, format, and for tables how to find the SMILES."""
    overrides = validate_overrides(overrides)
    container = sniff_container(path)
    if container == "zip":
        raise FormatError("nested zip archives are not supported")
    if container == "xlsx":
        return _detect_xlsx(path, overrides)
    raw, stream = _open_bytes(path, container)
    try:
        with raw, stream:
            data = stream.read(SAMPLE_BYTES + 1)
    except (OSError, EOFError, zlib.error) as e:
        raise FormatError(f"damaged gzip file ({e})") from None
    complete = len(data) <= SAMPLE_BYTES
    encoding, text = _decode_sample(data[:SAMPLE_BYTES], complete)
    if "\x00" in text:
        raise FormatError("binary file: not SDF, SMILES, CSV/TSV or XLSX")
    lines = [line.rstrip("\r") for line in text.split("\n")]
    if not complete:
        lines = lines[:-1]  # the sample may end mid-line
    det = {"container": container, "encoding": encoding, "warnings": []}
    if _looks_like_sdf(lines):
        return {**det, "format": "sdf"}
    if any(line.startswith("@<TRIPOS>") for line in lines[:200]):
        raise FormatError("MOL2 is not supported; convert to SDF")
    lines = lines[:SAMPLE_LINES]
    cache: dict[str, bool] = {}
    best = None
    errors = []  # (shape score, error) of candidates that failed, to report the most plausible one
    ext_pref = EXT_DELIMITER.get(_ext(path.name))
    for key in ([overrides["delimiter"]] if "delimiter" in overrides else DELIMITERS):
        rows = _split_rows(lines, key)
        if not rows:
            continue
        counts = Counter(len(r) for r in rows[: SAMPLE_ROWS + 1])
        mode, freq = counts.most_common(1)[0]
        consistent = mode > 1 and freq >= 0.9 * sum(counts.values())
        try:
            a = _analyze(rows, cache, overrides)
        except FormatError as e:
            errors.append(((consistent, mode), e))
            continue
        # tab is whitespace too, so a .smi with tabs prefers tab (stricter, matches S1's split)
        ext_ok = key == ext_pref or (ext_pref == "whitespace" and key == "tab")
        score = (a["n_parsed_all"], consistent, ext_ok, -DELIMITER_PRIORITY.index(key))
        if best is None or score > best[0]:
            best = (score, key, a)
    if best is None:
        if errors:
            raise max(errors, key=lambda x: x[0])[1]
        raise FormatError("not a recognizable SDF or table")
    _, key, a = best
    found = {**det, "format": "table", "delimiter": key, **a}
    try:
        _check_rate(a, overrides, det["warnings"])
    except FormatError as e:
        raise FormatError(str(e), found) from None
    return found


def _xlsx_open(path: Path):
    import openpyxl
    if not openpyxl.DEFUSEDXML:  # XML entity attacks; openpyxl only defends when defusedxml is installed
        raise FormatError("XLSX support needs the defusedxml package")
    with zipfile.ZipFile(path) as z:
        if sum(i.file_size for i in z.infolist()) > XLSX_MAX_UNCOMPRESSED:
            raise FormatError("the XLSX file is too large when uncompressed")
    try:
        return openpyxl.load_workbook(path, read_only=True, data_only=True)
    except Exception as e:  # openpyxl raises many types for damaged files
        raise FormatError(f"cannot read the XLSX file ({e})") from None


def _xlsx_rows(ws) -> Iterator[tuple[int, list[str]]]:
    for n, row in enumerate(ws.iter_rows(values_only=True), 1):
        cells = ["" if v is None else str(v).strip() for v in row]
        if any(cells):
            yield n, cells


def _detect_xlsx(path: Path, overrides: dict) -> dict:
    wb = _xlsx_open(path)
    try:
        sheets = wb.sheetnames
        if "sheet" in overrides and overrides["sheet"] not in sheets:
            raise FormatError(f"sheet {overrides['sheet']!r} not found; sheets: {sheets}")
        tried, closest = [], None
        for name in ([overrides["sheet"]] if "sheet" in overrides else sheets):
            rows = []
            for _, cells in _xlsx_rows(wb[name]):
                rows.append(cells)
                if len(rows) > SAMPLE_ROWS:
                    break
            if not rows:
                tried.append(f"{name}: empty")
                continue
            a = _analyze(rows, {}, overrides)
            rate = a["parsed"] / max(a["n_sample"], 1)
            if rate >= MIN_SMILES_RATE or "sheet" in overrides or overrides.get("smiles_column") is not None:
                det = {"container": "xlsx", "format": "table", "encoding": None, "delimiter": None,
                       "sheet": name, "sheets": sheets, "warnings": [], **a}
                _check_rate(a, overrides, det["warnings"])
                return det
            tried.append(f"{name}: best column {rate:.0%}")
            if closest is None or rate > closest[0]:
                closest = (rate, {"container": "xlsx", "format": "table", "encoding": None, "delimiter": None,
                                  "sheet": name, "sheets": sheets, "warnings": [], **a})
        raise FormatError("no sheet has a SMILES column (" + "; ".join(tried) + ")",
                          closest[1] if closest else None)
    finally:
        wb.close()


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def _text_rows(path: Path, det: dict, progress: Callable[[float], None] | None
               ) -> Iterator[tuple[str, list[str]]]:
    size = max(path.stat().st_size, 1)
    raw, stream = _open_bytes(path, det["container"])
    text = io.TextIOWrapper(stream, encoding=det["encoding"], errors="replace", newline="")
    with raw, text:
        if det["delimiter"] == "whitespace":
            rows = ((n, _split_ws(line)) for n, line in enumerate(text, 1))
        else:
            reader = csv.reader(text, delimiter=DELIMITERS[det["delimiter"]])
            rows = _csv_rows(reader)
        for k, (n, cells) in enumerate(rows):
            if progress and k % 100_000 == 0:
                progress(raw.consumed / size)
            yield f"line {n}", cells


def _csv_rows(reader) -> Iterator[tuple[int, list[str]]]:
    while True:
        try:
            row = next(reader)
        except StopIteration:
            return
        except csv.Error as e:
            raise FormatError(f"line {reader.line_num}: {e}; try another delimiter") from None
        yield reader.line_num, row


def _sheet_rows(path: Path, det: dict, progress: Callable[[float], None] | None
                ) -> Iterator[tuple[str, list[str]]]:
    wb = _xlsx_open(path)
    try:
        ws = wb[det["sheet"]]
        total = max(ws.max_row or 0, 1)
        for n, cells in _xlsx_rows(ws):
            if progress and n % 10_000 == 0:
                progress(min(n / total, 1.0))
            yield f"{det['sheet']}!{n}", cells
    finally:
        wb.close()


def convert(path: Path, det: dict, out_dir: Path, version: int,
            progress: Callable[[float], None] | None = None, taken: set[str] | None = None) -> dict:
    """Write the canonical file for one raw file; returns its name and record counts."""
    taken = taken if taken is not None else set()
    stem = safe_filename(file_stem(path.name))
    if det["format"] == "sdf":
        name = unique_name(f"{stem}.v{version}.sdf" + (".gz" if det["container"] == "gzip" else ""), taken)
        target = out_dir / name
        target.unlink(missing_ok=True)  # left by a crashed attempt; never a referenced version
        try:
            os.link(path, target)  # no copy: the raw file is never modified after upload
        except OSError:
            shutil.copy2(path, target)
        try:
            n = _count_sdf(target, progress)
        except BaseException:
            target.unlink(missing_ok=True)
            raise
        return {"canonical": name, "n_records": n, "n_empty_smiles": 0}

    name = unique_name(f"{stem}.v{version}.tsv.gz", taken)
    target = out_dir / name
    tmp = target.with_name(name + ".part")
    rows = (_sheet_rows(path, det, progress) if det["container"] == "xlsx"
            else _text_rows(path, det, progress))
    col, header = det["smiles_column"], det["header"]
    n = n_empty = 0
    try:
        with gzip.open(tmp, "wt", encoding="utf-8", newline="\n", compresslevel=5) as fh:
            fh.write("smiles\tsource\n")
            for loc, cells in rows:
                if not any(c.strip() for c in cells):
                    continue  # blank rows: S1 skips blank lines too
                if header:
                    header = False
                    continue
                smi = _CLEAN.sub(" ", cells[col]).strip() if col < len(cells) else ""
                fh.write(f"{smi}\t{loc}\n")  # empty SMILES stay, so S1 reports them as missing_smiles
                n += 1
                n_empty += not smi
        os.replace(tmp, target)
    except (OSError, EOFError, zlib.error) as e:
        tmp.unlink(missing_ok=True)
        raise FormatError(f"cannot read {path.name} ({e})") from None
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    return {"canonical": name, "n_records": n, "n_empty_smiles": n_empty}


def _count_sdf(path: Path, progress: Callable[[float], None] | None) -> int:
    size = max(path.stat().st_size, 1)
    n = 0
    try:
        for (_, _, block), consumed in iter_sdf_tasks(path, 32 * 1024 * 1024):
            n += sum(1 for _ in split_sdf_records(block))
            if progress:
                progress(consumed / size)
    except (OSError, EOFError, zlib.error) as e:
        raise FormatError(f"{path.name}: file is truncated or damaged ({e})") from None
    if n == 0:
        raise FormatError(f"{path.name}: no SDF records found")
    return n


# ---------------------------------------------------------------------------
# Review sample (standardized exactly as S1 will)
# ---------------------------------------------------------------------------

def _sample_records(canonical: Path, fmt: str, n: int) -> Iterator[tuple[str, str, Callable]]:
    """(locator, display input, standardize-callable) for the first n records."""
    if fmt == "sdf":
        k = 0
        for (_, _, block), _ in iter_sdf_tasks(canonical, 1 << 22, limit=n):
            for _, rec in split_sdf_records(block):
                k += 1
                title = rec.split(b"\n", 1)[0].decode("latin-1").strip() or f"record {k}"
                m = _M_END.search(rec)
                molblock = rec[:m.end()].decode("latin-1") if m else None
                yield f"record {k}", title[:200], molblock
                if k >= n:
                    return
    else:
        with gzip.open(canonical, "rt", encoding="utf-8", newline="") as fh:
            next(fh)
            for k, line in enumerate(fh):
                if k >= n:
                    return
                smi, _, loc = line.rstrip("\r\n").partition("\t")
                yield loc, smi, smi


def review(canonical: Path, fmt: str, std: Standardizer, n: int = REVIEW_RECORDS) -> dict:
    """Standardize the first n records like S1 and summarize what the full ingest will do."""
    actions: Counter = Counter()
    reasons: Counter = Counter()
    rows, rejects = [], []
    total = 0
    for loc, shown, item in _sample_records(canonical, fmt, n):
        total += 1
        out = {"source": loc, "input": shown[:300], "smiles": None, "action": None, "reject": None}
        if not item:
            out["reject"] = "no_molblock" if fmt == "sdf" else "missing_smiles"
        else:
            try:
                smi, act = std.from_molblock(item) if fmt == "sdf" else std.from_smiles(item)
                out["smiles"], out["action"] = smi, ACTION_NAMES[act]
            except StandardizeError as e:
                out["reject"] = e.reason
        if out["reject"]:
            reasons[out["reject"]] += 1
            if len(rejects) < REVIEW_REJECT_EXAMPLES:
                rejects.append(out)
        else:
            actions[out["action"]] += 1
        if len(rows) < REVIEW_ROWS:
            rows.append(out)
    n_rej = sum(reasons.values())
    warnings = []
    if total and n_rej / total > REJECT_WARN:
        warnings.append(f"{n_rej / total:.0%} of sampled records are rejected; "
                        "check the SMILES column, delimiter and header settings")
    return {"n": total, "ok": total - n_rej, "rejected": n_rej, "clean_actions": dict(actions),
            "reject_reasons": dict(reasons), "rows": rows, "reject_examples": rejects,
            "warnings": warnings}
