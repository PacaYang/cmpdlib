"""Library browsing for the UI: counts, CSV export, depictions, and ad-hoc SMARTS scans."""

from __future__ import annotations

import csv
import io
import threading
from datetime import datetime
from functools import lru_cache

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Response
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from rdkit import Chem
from rdkit.Chem import rdDepictor
from rdkit.Chem.Draw import rdMolDraw2D

from .. import query
from ..chem import compile_smarts
from ..db import Library
from ..jobs import check_id, start_job
from ..state import ACTIVE
from .deps import AppState, FilterBody, check_filters, custom_flags, get_state, molecule_filters
from .schemas import JobOut, MoleculePage, molecule_from_row

router = APIRouter(prefix="/api/v1")
rdDepictor.SetPreferCoordGen(True)

EXPORT_CHUNK = 10_000
FLOAT_COLUMNS = {"mw", "logp"}
MAX_ACTIVE_SCANS = 2
SVG_HEADERS = {"Cache-Control": "public, max-age=86400",
               "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'",
               "X-Content-Type-Options": "nosniff"}


# ---- library slots and counts ---------------------------------------------

@router.get("/libraries")
def libraries(s: AppState = Depends(get_state)):
    """Which builds exist (full, subset) with a one-line summary each, for the UI selector."""
    out = []
    for subset in (False, True):
        try:
            lib = s.library(subset)
        except HTTPException:
            out.append({"slot": "subset" if subset else "full", "available": False})
            continue
        info, counts = lib.build_info(), lib.stats().get("counts", {})
        out.append({"slot": "subset" if subset else "full", "available": True, "run_id": info.get("run_id"),
                    "published_at": datetime.fromtimestamp(lib.path.stat().st_mtime).isoformat(timespec="seconds"),
                    "molecules": counts.get("final_molecules"), "clusters": counts.get("clusters"),
                    "vendors": [v["name"] for v in lib.vendors()]})
    return out


HIST_MW = (0.0, 1000.0, 20.0)    # (min, max, step) of the MW axis
HIST_LOGP = (-6.0, 10.0, 0.4)
_hist_cache: dict[str, dict] = {}
_hist_lock = threading.Lock()


@router.get("/histogram")
def histogram(subset: bool = False, s: AppState = Depends(get_state)):
    """MW x logP counts over the whole build (values outside the axes fall in the edge bins).
    Computed once per build file (about 5 s for 11M molecules) and cached."""
    lib = s.library(subset)
    key = str(lib.path)
    with _hist_lock:
        if key not in _hist_cache:
            (m0, m1, ms), (l0, l1, ls) = HIST_MW, HIST_LOGP
            nm, nl = round((m1 - m0) / ms), round((l1 - l0) / ls)
            counts = [[0] * nl for _ in range(nm)]
            conn = lib.connect()
            try:
                rows = conn.execute(
                    "SELECT min(max(CAST((mw - ?) / ? AS INTEGER), 0), ?) AS i,"
                    " min(max(CAST((logp - ?) / ? AS INTEGER), 0), ?) AS j, count(*)"
                    " FROM molecules GROUP BY i, j", (m0, ms, nm - 1, l0, ls, nl - 1)).fetchall()
            finally:
                conn.close()
            for i, j, n in rows:
                counts[i][j] = n
            _hist_cache.clear()  # one build at a time is plenty
            _hist_cache[key] = {"mw": {"min": m0, "max": m1, "step": ms},
                                "logp": {"min": l0, "max": l1, "step": ls},
                                "counts": counts, "total": sum(map(sum, counts))}
        return _hist_cache[key]


@router.get("/molecules/count")
def count_molecules(filters: dict = Depends(molecule_filters), subset: bool = False,
                    s: AppState = Depends(get_state)):
    lib = s.library(subset)
    check_filters(lib, filters)
    if not s.count_slots.acquire(timeout=30):
        raise HTTPException(503, "too many counts running; try again")
    conn = lib.connect()
    try:
        return lib.count(conn, **filters)
    finally:
        conn.close()
        s.count_slots.release()


# ---- CSV export -------------------------------------------------------------

def export_columns(lib: Library) -> list[str]:
    # vendor_mask is internal: its bits are reassigned per build; `vendors` carries the names
    return [c for c in lib.columns if c != "vendor_mask"]


def _csv_bytes(rows, cols: list[str], header: bool = False) -> bytes:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    if header:
        w.writerow(cols)
    for r in rows:
        w.writerow([("" if r[c] is None else f"{r[c]:.4f}") if c in FLOAT_COLUMNS else
                    ("" if r[c] is None else r[c]) for c in cols])
    return buf.getvalue().encode("utf-8")


def _attachment(lib: Library, suffix: str = "") -> dict:
    run_id = lib.build_info().get("run_id") or "library"
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return {"Content-Disposition": f'attachment; filename="vendorlib_{run_id}{suffix}_{stamp}.csv"'}


def _stream(lib: Library, close_lib: bool, batches):
    """Async CSV body. Each batch is fetched in a worker thread on a private connection; the
    connection is closed in finally, also when the client cancels the download."""
    cols = export_columns(lib)

    async def body():
        conn = lib.connect()
        it = batches(conn, cols)
        try:
            yield _csv_bytes([], cols, header=True)
            while (rows := await run_in_threadpool(next, it, None)) is not None:
                yield await run_in_threadpool(_csv_bytes, rows, cols)
        finally:
            conn.close()
            if close_lib:
                lib.close()
    return body()


@router.get("/molecules/export.csv")
def export_molecules(filters: dict = Depends(molecule_filters), subset: bool = False,
                     s: AppState = Depends(get_state)):
    lib = s.library(subset)
    check_filters(lib, filters)

    def batches(conn, cols):
        return lib.iter_rows(conn, cols, EXPORT_CHUNK, **filters)
    return StreamingResponse(_stream(lib, False, batches), media_type="text/csv; charset=utf-8",
                             headers=_attachment(lib))


# ---- depictions and SMARTS validation --------------------------------------

@lru_cache(maxsize=4096)
def _svg(kind: str, text: str, w: int, h: int) -> str | None:
    mol = Chem.MolFromSmiles(text) if kind == "smiles" else Chem.MolFromSmarts(text)
    if mol is None:
        return None
    try:
        if kind == "smarts":
            mol.UpdatePropertyCache(strict=False)
        rdDepictor.Compute2DCoords(mol)
        d = rdMolDraw2D.MolDraw2DSVG(w, h)
        opts = d.drawOptions()
        opts.clearBackground = False
        opts.padding = 0.08
        opts.bondLineWidth = 1.5
        if kind == "smarts":
            d.DrawMolecule(mol)
        else:
            rdMolDraw2D.PrepareAndDrawMolecule(d, mol)
        d.FinishDrawing()
        return d.GetDrawingText()
    except (RuntimeError, ValueError):
        return None


@router.get("/depict.svg")
def depict(smiles: str | None = Query(None, max_length=2000), smarts: str | None = Query(None, max_length=1000),
           w: int = Query(240, ge=60, le=800), h: int = Query(180, ge=60, le=800)):
    if bool(smiles) == bool(smarts):
        raise HTTPException(400, "give exactly one of smiles or smarts")
    svg = _svg("smiles" if smiles else "smarts", smiles or smarts, w, h)
    if svg is None:
        raise HTTPException(400, "cannot depict this structure")
    return Response(svg, media_type="image/svg+xml", headers=SVG_HEADERS)


@router.get("/smarts/validate")
def validate_smarts(smarts: str = Query(..., max_length=query.MAX_PATTERN_CHARS)):
    try:
        patt = compile_smarts(smarts)
    except ValueError:
        return {"valid": False, "error": "invalid SMARTS"}
    return {"valid": True, "error": None, "n_atoms": patt.GetNumAtoms()}


# ---- SMARTS scan jobs -------------------------------------------------------

class SmartsItem(BaseModel):
    pattern: str = Field(..., min_length=1, max_length=query.MAX_PATTERN_CHARS)
    mode: str = Field("exclude", pattern="^(exclude|require)$")


class QueryRequest(BaseModel):
    subset: bool = False
    filters: FilterBody = FilterBody()
    smarts: list[SmartsItem] = Field(..., min_length=1, max_length=query.MAX_PATTERNS)


_submit_lock = threading.Lock()


@router.post("/queries", response_model=JobOut, status_code=202)
def start_query(req: QueryRequest, s: AppState = Depends(get_state)):
    try:
        smarts = query.validate_patterns([i.model_dump() for i in req.smarts])
    except ValueError as e:
        raise HTTPException(400, str(e))
    lib = s.library(req.subset)
    filters = req.filters.model_dump()
    check_filters(lib, filters)
    params = {"library_path": str(lib.path), "build_run_id": lib.build_info().get("run_id"),
              "subset": req.subset, "filters": filters, "smarts": smarts}
    s.reap()
    cfg, state = s.config(), s.state()
    try:
        with _submit_lock:
            state.reap_dead()
            active = [j for j in state.list_jobs("smarts", 20) if j["status"] in ACTIVE]
            if len(active) >= MAX_ACTIVE_SCANS:
                raise HTTPException(409, f"{len(active)} SMARTS scans are already running; cancel one first")
            proc, job = start_job(cfg, s.config_path, state, "smarts", params)
        s.children[job["job_id"]] = proc
        return job
    finally:
        state.close()


def _finished_query(s: AppState, job_id: str) -> dict:
    try:
        check_id(job_id)
    except ValueError:
        raise HTTPException(404, f"unknown job {job_id!r}")
    state = s.state()
    try:
        state.reap_dead()
        job = state.get_job(job_id)
    finally:
        state.close()
    if job is None or job["kind"] != "smarts":
        raise HTTPException(404, f"unknown SMARTS scan {job_id!r}")
    if job["status"] != "done":
        raise HTTPException(409, f"the scan is {job['status']}")
    return job


def _result_ids(s: AppState, job: dict, centroids: bool) -> np.ndarray:
    try:
        return query.load_result(s.config(), job["job_id"], centroids)
    except FileNotFoundError:
        raise HTTPException(410, "this scan's results were cleaned up; run it again")


@router.get("/queries/{job_id}/molecules", response_model=MoleculePage)
def query_molecules(job_id: str, after_id: int = Query(0, ge=0), limit: int = Query(48, ge=1, le=1000),
                    centroids: bool = False, s: AppState = Depends(get_state)):
    job = _finished_query(s, job_id)
    ids = _result_ids(s, job, centroids)
    start = int(np.searchsorted(ids, after_id, side="right"))
    page = ids[start:start + limit]
    lib, close = s.library_at(job["result"]["library_path"])
    try:
        rows = lib.rows_by_ids(page)
        flags = custom_flags(lib)
    finally:
        if close:
            lib.close()
    more = start + limit < len(ids)
    return {"items": [molecule_from_row(r, flags) for r in rows],
            "next_after_id": int(page[-1]) if more and len(page) else None}


@router.get("/queries/{job_id}/export.csv")
def export_query(job_id: str, centroids: bool = False, s: AppState = Depends(get_state)):
    job = _finished_query(s, job_id)
    ids = np.asarray(_result_ids(s, job, centroids))
    lib, close = s.library_at(job["result"]["library_path"])

    def batches(conn, cols):
        for k in range(0, len(ids), EXPORT_CHUNK):
            yield lib.rows_by_ids(ids[k:k + EXPORT_CHUNK], conn, cols)
    return StreamingResponse(_stream(lib, close, batches), media_type="text/csv; charset=utf-8",
                             headers=_attachment(lib, "_smarts"))
