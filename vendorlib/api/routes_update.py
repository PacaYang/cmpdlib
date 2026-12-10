"""Library updates from the UI: upload a vendor file or give a link, review, apply, rebuild plan."""

from __future__ import annotations

import os
import shutil
import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import Response
from pydantic import BaseModel, Field
from starlette.requests import ClientDisconnect

from .. import uploads
from ..config import MAX_VENDORS, VENDOR_NAME, Config
from ..formats import FormatError, validate_overrides
from ..jobs import cancel_process, start_job
from ..runner import MARKER, Runner
from ..state import ACTIVE as JOB_ACTIVE, StateDB, new_run_id, now
from .deps import AppState, get_state, save_vendors
from .schemas import UploadOut

router = APIRouter(prefix="/api/v1")
WRITE_BUFFER = 8 * 1024 * 1024
_process_lock = threading.Lock()


class DeclaredFile(BaseModel):
    name: str = Field(..., min_length=1, max_length=255)
    size: int = Field(..., ge=1)


class UploadRequest(BaseModel):
    vendor: str = Field(..., pattern=VENDOR_NAME)
    new_vendor: bool = False
    url: str | None = Field(None, max_length=4000)
    files: list[DeclaredFile] = Field(default_factory=list, max_length=uploads.MAX_FILES)


class ProcessRequest(BaseModel):
    overrides: dict[str, dict[str, Any]] = Field(
        default_factory=dict, description="per input file: delimiter, header, smiles_column, sheet")


def _get(cfg: Config, upload_id: str) -> dict:
    try:
        return uploads.read(cfg, upload_id)
    except KeyError:
        raise HTTPException(404, f"unknown upload {upload_id!r}")


def _reconcile(cfg: Config, state: StateDB, rec: dict) -> tuple[dict, dict | None]:
    """Attach the processing job; mark the upload failed if its job died without saying so."""
    job = state.get_job(rec["job_id"]) if rec.get("job_id") else None
    if rec["status"] in uploads.ACTIVE and job and job["status"] in ("failed", "cancelled"):
        err = job["error"] or job["status"]
        rec = uploads.update(cfg, rec["upload_id"], lambda r: r.update(status="failed", error=err))
    return rec, job


def _out(cfg: Config, state: StateDB, rec: dict) -> dict:
    rec, job = _reconcile(cfg, state, rec)
    return {**rec, "job": job, "used_by": uploads.users_of(cfg, state, rec["upload_id"])}


def _start_processing(s: AppState, cfg: Config, state: StateDB, upload_id: str,
                      overrides: dict | None = None) -> dict:
    with _process_lock:
        rec, _ = _reconcile(cfg, state, _get(cfg, upload_id))
        if rec["status"] in uploads.ACTIVE and rec.get("job_id"):
            job = state.get_job(rec["job_id"])
            if job and job["status"] in JOB_ACTIVE:
                raise HTTPException(409, "this upload is already being processed")
        job_id = new_run_id()

        def queue(r):
            r.update(status="queued", job_id=job_id, error=None)
            if overrides is not None:
                r["overrides"] = overrides
        uploads.update(cfg, upload_id, queue)
        proc, _ = start_job(cfg, s.config_path, state, "upload", {"upload_id": upload_id}, job_id=job_id)
    s.children[job_id] = proc
    return _get(cfg, upload_id)


@router.get("/uploads", response_model=list[UploadOut])
def list_uploads(s: AppState = Depends(get_state)):
    s.reap()  # the UI polls this while uploads are processed; collect finished job processes
    cfg, state = s.config(), s.state()
    try:
        state.reap_dead()
        return [_out(cfg, state, r) for r in uploads.list_all(cfg)]
    finally:
        state.close()


@router.post("/uploads", response_model=UploadOut, status_code=201)
def create_upload(req: UploadRequest, s: AppState = Depends(get_state)):
    cfg = s.config()
    exists = any(v.name == req.vendor for v in cfg.vendors)
    if req.new_vendor and exists:
        raise HTTPException(409, f"vendor {req.vendor!r} already exists; choose it to replace its files")
    if not req.new_vendor and not exists:
        raise HTTPException(404, f"unknown vendor {req.vendor!r}")
    if req.new_vendor and len(cfg.vendors) >= MAX_VENDORS:
        raise HTTPException(422, f"at most {MAX_VENDORS} vendors are supported")
    try:
        rec = uploads.create(cfg, req.vendor, req.new_vendor, req.url, [f.model_dump() for f in req.files])
    except OverflowError as e:
        raise HTTPException(413, str(e))
    except ValueError as e:
        raise HTTPException(400, str(e))
    except OSError as e:
        raise HTTPException(507, str(e))
    state = s.state()
    try:
        if req.url:
            rec = _start_processing(s, cfg, state, rec["upload_id"])
        return _out(cfg, state, rec)
    finally:
        state.close()


@router.get("/uploads/{upload_id}", response_model=UploadOut)
def get_upload(upload_id: str, s: AppState = Depends(get_state)):
    s.reap()
    cfg, state = s.config(), s.state()
    try:
        state.reap_dead()
        return _out(cfg, state, _get(cfg, upload_id))
    finally:
        state.close()


@router.put("/uploads/{upload_id}/files/{name}", response_model=UploadOut)
async def put_file(upload_id: str, name: str, request: Request, s: AppState = Depends(get_state)):
    """Raw request body = file content. Streamed to disk; never parsed as multipart, which would
    spool the whole file to /tmp first."""
    cfg = s.config()
    rec = _get(cfg, upload_id)
    if rec["source"]["type"] != "file" or rec["status"] != "awaiting_files":
        raise HTTPException(409, f"this upload does not accept files (status: {rec['status']})")
    entry = next((f for f in rec["source"]["files"] if f["name"] == name), None)
    if entry is None:
        raise HTTPException(404, f"{name!r} is not a declared file of this upload")
    if entry["received"]:
        raise HTTPException(409, f"{name!r} was already uploaded")
    declared = entry["size"]
    length = request.headers.get("content-length")
    if length is not None and (not length.isdigit() or int(length) != declared):
        raise HTTPException(400, f"Content-Length {length} differs from the declared size {declared}")
    key = (upload_id, name)
    with s.lock:
        if key in s.receiving:
            raise HTTPException(409, f"{name!r} is already being uploaded")
        s.receiving.add(key)
    raw = uploads.upload_dir(cfg, upload_id) / "raw"
    target, tmp = raw / name, raw / (name + ".part")
    fh = None
    try:
        try:
            uploads.check_disk(raw, declared)
        except OSError as e:
            raise HTTPException(507, str(e))
        fh = await run_in_threadpool(open, tmp, "wb")
        n, buf = 0, bytearray()
        try:
            async for chunk in request.stream():
                n += len(chunk)
                if n > declared:
                    raise HTTPException(400, f"more data than the declared size {declared}")
                buf += chunk
                if len(buf) >= WRITE_BUFFER:
                    data, buf = buf, bytearray()
                    await run_in_threadpool(fh.write, data)
        except ClientDisconnect:
            return Response(status_code=400)  # nobody is listening; finally removes the partial file
        if buf:
            await run_in_threadpool(fh.write, buf)
        await run_in_threadpool(fh.close)
        fh = None
        if n != declared:
            raise HTTPException(400, f"received {n} of {declared} bytes")
        os.replace(tmp, target)
        rec = await run_in_threadpool(uploads.mark_received, cfg, upload_id, name, n)
    finally:
        if fh is not None:
            fh.close()
        tmp.unlink(missing_ok=True)
        with s.lock:
            s.receiving.discard(key)
    return await run_in_threadpool(_after_put, s, cfg, rec)


def _after_put(s: AppState, cfg: Config, rec: dict) -> dict:
    state = s.state()
    try:
        if rec["status"] == "uploaded":  # all declared files are here: detect and convert
            rec = _start_processing(s, cfg, state, rec["upload_id"])
        return _out(cfg, state, rec)
    finally:
        state.close()


@router.post("/uploads/{upload_id}/process", response_model=UploadOut, status_code=202)
def process_upload(upload_id: str, req: ProcessRequest | None = None, s: AppState = Depends(get_state)):
    """Re-run detection and conversion, e.g. with a different SMILES column."""
    cfg = s.config()
    rec = _get(cfg, upload_id)
    if rec["status"] == "awaiting_files":
        raise HTTPException(409, "some files have not been uploaded yet")
    overrides = None
    if req is not None:
        known = {f["input"] for f in rec.get("files") or []}
        overrides = {}
        for name, o in req.overrides.items():
            if name not in known:
                raise HTTPException(400, f"{name!r} is not a file of this upload")
            try:
                overrides[name] = validate_overrides(o)
            except FormatError as e:
                raise HTTPException(400, f"{name}: {e}")
    state = s.state()
    try:
        return _out(cfg, state, _start_processing(s, cfg, state, upload_id, overrides))
    finally:
        state.close()


@router.post("/uploads/{upload_id}/apply", response_model=UploadOut)
def apply_upload(upload_id: str, s: AppState = Depends(get_state)):
    """Point the vendor at this upload's converted files (vendors.yaml). A rebuild is started separately."""
    with s.config_lock:
        cfg = s.config()
        rec = _get(cfg, upload_id)
        if rec["status"] != "ready":
            raise HTTPException(409, f"the upload is not ready (status: {rec['status']})")
        prior = rec.get("applied")
        if prior and prior["version"] == rec["version"]:
            raise HTTPException(409, "this version is already applied")
        existing = next((v for v in cfg.vendors if v.name == rec["vendor"]), None)
        try:
            if existing is None:
                if not rec["new_vendor"]:
                    raise HTTPException(409, f"vendor {rec['vendor']!r} no longer exists")
                spec = uploads.build_spec(cfg, rec)
                vendors = cfg.vendors + [spec]
            else:
                if rec["new_vendor"] and not prior:
                    raise HTTPException(409, f"a vendor named {rec['vendor']!r} was added meanwhile")
                # keep enabled and position, so the vendor keeps its bit in vendor_mask
                spec = uploads.build_spec(cfg, rec, enabled=existing.enabled)
                vendors = [spec if v.name == existing.name else v for v in cfg.vendors]
        except ValueError as e:
            raise HTTPException(409, str(e))
        save_vendors(s, cfg, vendors)
        replaced = existing.model_dump(mode="json") if existing else None
        rec = uploads.update(cfg, upload_id, lambda r: r.update(applied={
            "at": now(), "version": r["version"], "vendor": spec.name,
            "spec": spec.model_dump(mode="json"), "replaced": replaced}))
    state = s.state()
    try:
        return _out(s.config(), state, rec)
    finally:
        state.close()


@router.delete("/uploads/{upload_id}", status_code=204)
def delete_upload(upload_id: str, s: AppState = Depends(get_state)):
    with s.config_lock:
        cfg, state = s.config(), s.state()
        try:
            state.reap_dead()
            rec, job = _reconcile(cfg, state, _get(cfg, upload_id))
            users = uploads.users_of(cfg, state, upload_id)
            if users:
                raise HTTPException(409, "its files are in use: " + "; ".join(users))
            if job and job["status"] in JOB_ACTIVE:
                cancel_process(job["pid"])
                raise HTTPException(409, "processing is still running; it was asked to stop, try again shortly")
            if any(k[0] == upload_id for k in s.receiving):
                raise HTTPException(409, "a file is still being uploaded")
            shutil.rmtree(uploads.upload_dir(cfg, upload_id))
        finally:
            state.close()


# ---- what a rebuild would do ------------------------------------------------

@router.get("/plan")
def rebuild_plan(subset: int | None = Query(None, ge=1), s: AppState = Depends(get_state)):
    """Stage keys for the current vendors.yaml, compared with the cache and the published build."""
    cfg = s.config()
    runner = Runner(cfg, subset=subset)
    try:
        keys = runner.plan()
    except (FileNotFoundError, ValueError) as e:
        raise HTTPException(400, str(e))
    published: dict = {}
    try:
        published = s.library(subset is not None).build_info().get("stage_keys") or {}
    except HTTPException:
        pass
    state = s.state()
    try:
        durations = state.last_stage_durations(subset is not None)
        active = [r["run_id"] for r in state.active_runs()]
    finally:
        state.close()
    stages = [{"stage": name, "key": key, "cached": (runner.dirs[name] / MARKER).exists(),
               "published": published.get(name) == key, "last_seconds": durations.get(name)}
              for name, key in keys.items()]
    to_run = {st["stage"]: st for st in stages if not st["cached"]}
    secs = [st["last_seconds"] or 0 for name, st in to_run.items() if name not in ("s4", "s7")]
    secs.append(max([to_run[n]["last_seconds"] or 0 for n in ("s4", "s7") if n in to_run], default=0))
    return {
        "subset": subset, "stages": stages,
        "up_to_date": not to_run and all(st["published"] for st in stages),
        "publish_only": not to_run and not all(st["published"] for st in stages),
        "to_run": list(to_run), "vendors_to_ingest": [n.split(":", 1)[1] for n in to_run if n.startswith("s1:")],
        "gpu": "s4" in to_run, "estimated_seconds": sum(secs),
        "unknown_duration": [n for n, st in to_run.items() if st["last_seconds"] is None],
        "active_runs": active,
    }
