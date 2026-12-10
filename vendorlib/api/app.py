"""FastAPI app and web UI. Start with: python -m vendorlib serve  (binds 127.0.0.1:8000 by default).

Long work never runs in the API process: POST /runs starts `python -m vendorlib run` and
SMARTS scans / upload processing start `python -m vendorlib job <id>` as detached
subprocesses, which record progress in work/state.db; the API only reads it.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from ..chem import StandardizeError
from ..config import DEFAULT_CONFIG, PROJECT_ROOT, Config, VendorSpec
from ..jobs import cancel_process, check_id, spawn_process
from ..readers import preview
from ..state import StateDB, new_run_id, now
from . import routes_library, routes_update
from .deps import AppState, custom_flags, get_state, lock_held, molecule_filters, save_vendors
from .schemas import (ClusterOut, JobOut, LookupOut, MoleculeDetail, MoleculePage, PreviewRecord, RunOut,
                      RunRequest, VendorOut, molecule_from_row)
from .security import OriginCheck

API = "/api/v1"
UI_DIST = PROJECT_ROOT / "frontend" / "dist"


def _read_tail(path: Path, tail: int) -> str:
    with open(path, "rb") as fh:
        fh.seek(0, os.SEEK_END)
        fh.seek(max(0, fh.tell() - 400 * tail))
        lines = fh.read().decode("utf-8", "replace").splitlines()
    return "\n".join(lines[-tail:])


def create_app(config_path: str | Path = DEFAULT_CONFIG, ui_dir: Path | None = UI_DIST) -> FastAPI:
    st = AppState(Path(config_path))
    cfg0 = st.config()
    app = FastAPI(title="vendorlib", version="1", description="Compiled vendor screening library")
    # Added last = outermost: host check, then origin check, then CORS.
    if cfg0.api.cors_origins:
        app.add_middleware(CORSMiddleware, allow_origins=cfg0.api.cors_origins,
                           allow_methods=["*"], allow_headers=["*"])
    app.add_middleware(OriginCheck, allowed_origins=cfg0.api.cors_origins)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=cfg0.api.allowed_hosts)
    app.state.vendorlib = st

    # ---- health ---------------------------------------------------------
    @app.get(f"{API}/health")
    def health():
        return {"ok": True, "time": now()}

    # ---- vendors (edit config/vendors.yaml) -----------------------------
    def _vendor_out(cfg: Config, spec: VendorSpec, built: dict) -> VendorOut:
        files = cfg.resolve_files(spec)
        return VendorOut(**spec.model_dump(),
                         resolved_files=[os.path.relpath(f, cfg.data_root) for f in files],
                         total_bytes=sum(f.stat().st_size for f in files), last_build=built.get(spec.name))

    def _built_vendors(s: AppState) -> dict:
        try:
            return {v["name"]: v for v in s.library().vendors()}
        except HTTPException:
            return {}

    @app.get(f"{API}/vendors", response_model=list[VendorOut])
    def list_vendors(s: AppState = Depends(get_state)):
        cfg = s.config()
        built = _built_vendors(s)
        return [_vendor_out(cfg, v, built) for v in cfg.vendors]

    @app.post(f"{API}/vendors", response_model=VendorOut, status_code=201)
    def add_vendor(spec: VendorSpec, s: AppState = Depends(get_state)):
        with s.config_lock:
            cfg = s.config()
            if any(v.name == spec.name for v in cfg.vendors):
                raise HTTPException(409, f"vendor {spec.name!r} already exists")
            new = save_vendors(s, cfg, cfg.vendors + [spec])
        return _vendor_out(new, spec, {})

    @app.put(f"{API}/vendors/{{name}}", response_model=VendorOut)
    def update_vendor(name: str, spec: VendorSpec, s: AppState = Depends(get_state)):
        if spec.name != name:
            raise HTTPException(400, "vendor name in body must match the URL")
        with s.config_lock:
            cfg = s.config()
            if not any(v.name == name for v in cfg.vendors):
                raise HTTPException(404, f"unknown vendor {name!r}")
            new = save_vendors(s, cfg, [spec if v.name == name else v for v in cfg.vendors])
        return _vendor_out(new, spec, _built_vendors(s))

    @app.delete(f"{API}/vendors/{{name}}", status_code=204)
    def delete_vendor(name: str, s: AppState = Depends(get_state)):
        with s.config_lock:
            cfg = s.config()
            if not any(v.name == name for v in cfg.vendors):
                raise HTTPException(404, f"unknown vendor {name!r}")
            save_vendors(s, cfg, [v for v in cfg.vendors if v.name != name])

    @app.post(f"{API}/vendors/{{name}}/preview", response_model=list[PreviewRecord])
    def preview_vendor(name: str, n: int = Query(20, ge=1, le=200), s: AppState = Depends(get_state)):
        cfg = s.config()
        try:
            spec = cfg.vendor(name)
        except KeyError:
            raise HTTPException(404, f"unknown vendor {name!r}")
        files = cfg.resolve_files(spec)
        if not files:
            raise HTTPException(400, f"no files match {spec.files}")
        try:
            return preview(files[0], spec, n, str(cfg.path(cfg.salts_file)) if cfg.salts_file else None)
        except ValueError as e:
            raise HTTPException(400, str(e))

    # ---- runs -----------------------------------------------------------
    def _run_or_404(state: StateDB, run_id: str) -> dict:
        run = state.get_run(run_id)
        if run is None:
            raise HTTPException(404, f"unknown run {run_id!r}")
        return run

    @app.get(f"{API}/runs", response_model=list[RunOut])
    def list_runs(limit: int = Query(20, ge=1, le=200), s: AppState = Depends(get_state)):
        s.reap()
        state = s.state()
        try:
            state.reap_dead()
            return [state.get_run(r["run_id"]) for r in state.list_runs(limit)]
        finally:
            state.close()

    @app.post(f"{API}/runs", response_model=RunOut, status_code=202)
    def start_run(req: RunRequest, s: AppState = Depends(get_state)):
        s.reap()
        cfg = s.config()
        state = s.state()
        try:
            if state.active_runs() or lock_held(cfg):
                raise HTTPException(409, "a pipeline run is already active")
            run_id = new_run_id()
            log_path = cfg.work / "logs" / f"{run_id}.log"
            state.create_run(run_id, req.model_dump(), cfg.model_dump(mode="json"), str(log_path))
            cmd = [sys.executable, "-m", "vendorlib", "--config", str(s.config_path), "run", "--run-id", run_id]
            for f in req.force:
                cmd += ["--force", f]
            if req.until:
                cmd += ["--until", req.until]
            if req.subset:
                cmd += ["--subset", str(req.subset)]
            proc = spawn_process(cmd, log_path)
            s.children[run_id] = proc
            state.update_run(run_id, pid=proc.pid)
            return state.get_run(run_id)
        finally:
            state.close()

    @app.get(f"{API}/runs/{{run_id}}", response_model=RunOut)
    def get_run(run_id: str, s: AppState = Depends(get_state)):
        s.reap()
        state = s.state()
        try:
            state.reap_dead()
            return _run_or_404(state, run_id)
        finally:
            state.close()

    @app.post(f"{API}/runs/{{run_id}}/cancel", response_model=RunOut)
    def cancel_run(run_id: str, s: AppState = Depends(get_state)):
        state = s.state()
        try:
            state.reap_dead()  # a dead run's PID may since belong to another process
            run = _run_or_404(state, run_id)
            if run["status"] not in ("queued", "running") or not run["pid"]:
                raise HTTPException(409, f"run is {run['status']}")
            cancel_process(run["pid"])  # the runner records "cancelled" itself
            return _run_or_404(state, run_id)
        finally:
            state.close()

    @app.get(f"{API}/runs/{{run_id}}/log", response_class=PlainTextResponse)
    def run_log(run_id: str, tail: int = Query(200, ge=1, le=10000), s: AppState = Depends(get_state)):
        cfg = s.config()
        state = s.state()
        try:
            run = _run_or_404(state, run_id)
        finally:
            state.close()
        path = Path(run["log_path"]) if run.get("log_path") else None
        if path is None or not path.exists():
            try:  # runs started from the CLI have no log_path; use the conventional name if present
                path = cfg.work / "logs" / f"{check_id(run_id)}.log"
            except ValueError:
                path = cfg.work / "logs" / (run_id.replace("/", "_") + ".log")
        if not path.exists():
            raise HTTPException(404, "no log for this run")
        return _read_tail(path, tail)

    # ---- jobs (SMARTS scans, upload processing) --------------------------
    def _job_or_404(state: StateDB, job_id: str) -> dict:
        try:
            check_id(job_id)
        except ValueError:
            raise HTTPException(404, f"unknown job {job_id!r}")
        job = state.get_job(job_id)
        if job is None:
            raise HTTPException(404, f"unknown job {job_id!r}")
        return job

    @app.get(f"{API}/jobs/{{job_id}}", response_model=JobOut)
    def get_job(job_id: str, s: AppState = Depends(get_state)):
        s.reap()
        state = s.state()
        try:
            state.reap_dead()
            return _job_or_404(state, job_id)
        finally:
            state.close()

    @app.post(f"{API}/jobs/{{job_id}}/cancel", response_model=JobOut)
    def cancel_job(job_id: str, s: AppState = Depends(get_state)):
        state = s.state()
        try:
            state.reap_dead()
            job = _job_or_404(state, job_id)
            if job["status"] not in ("queued", "running") or not job["pid"]:
                raise HTTPException(409, f"job is {job['status']}")
            cancel_process(job["pid"])
            return _job_or_404(state, job_id)
        finally:
            state.close()

    @app.get(f"{API}/jobs/{{job_id}}/log", response_class=PlainTextResponse)
    def job_log(job_id: str, tail: int = Query(200, ge=1, le=10000), s: AppState = Depends(get_state)):
        state = s.state()
        try:
            job = _job_or_404(state, job_id)
        finally:
            state.close()
        if not job.get("log_path") or not Path(job["log_path"]).exists():
            raise HTTPException(404, "no log for this job")
        return _read_tail(Path(job["log_path"]), tail)

    # ---- library --------------------------------------------------------
    @app.get(f"{API}/library")
    def library_info(subset: bool = False, s: AppState = Depends(get_state)):
        lib = s.library(subset)
        return {"path": str(lib.path), "build_info": lib.build_info(), "vendors": lib.vendors()}

    @app.get(f"{API}/stats")
    def library_stats(subset: bool = False, s: AppState = Depends(get_state)):
        return s.library(subset).stats()

    @app.get(f"{API}/filters")
    def library_filters(subset: bool = False, s: AppState = Depends(get_state)):
        return s.library(subset).filters()

    @app.get(f"{API}/molecules", response_model=MoleculePage)
    def molecules(filters: dict = Depends(molecule_filters),
                  after_id: int = Query(0, ge=0), limit: int = Query(100, ge=1, le=1000),
                  subset: bool = False, s: AppState = Depends(get_state)):
        lib = s.library(subset)
        try:
            rows = lib.query_molecules(after_id=after_id, limit=limit, **filters)
        except (KeyError, ValueError) as e:
            raise HTTPException(400, e.args[0] if e.args else str(e))
        flags = custom_flags(lib)
        return {"items": [molecule_from_row(r, flags) for r in rows],
                "next_after_id": rows[-1]["id"] if len(rows) == limit else None}

    @app.get(f"{API}/molecules/lookup", response_model=LookupOut)
    def lookup(smiles: str = Query(..., min_length=1, max_length=2000), subset: bool = False,
               s: AppState = Depends(get_state)):
        lib = s.library(subset)
        try:
            std, _ = s.standardizer().from_smiles(smiles)
        except StandardizeError as e:
            return {"query": smiles, "standardized": None, "error": e.reason}
        hit = lib.lookup(std)
        if hit is None:
            return {"query": smiles, "standardized": std}
        return {"query": smiles, "standardized": std, "match": hit["match"],
                "molecule": molecule_from_row(hit["molecule"], custom_flags(lib))}

    # `:int` so /molecules/count and /molecules/export.csv (routes_library) don't match here
    @app.get(f"{API}/molecules/{{mol_id:int}}", response_model=MoleculeDetail)
    def molecule(mol_id: int, subset: bool = False, s: AppState = Depends(get_state)):
        lib = s.library(subset)
        row = lib.get_molecule(mol_id)
        if row is None:
            raise HTTPException(404, f"no molecule {mol_id}")
        return molecule_from_row(row, custom_flags(lib))

    @app.get(f"{API}/clusters/{{cluster_id:int}}", response_model=ClusterOut)
    def cluster(cluster_id: int, limit: int = Query(1000, ge=1, le=1000), subset: bool = False,
                s: AppState = Depends(get_state)):
        lib = s.library(subset)
        row = lib.get_cluster(cluster_id, limit)
        if row is None:
            raise HTTPException(404, f"no cluster {cluster_id}")
        flags = custom_flags(lib)
        row["members"] = [molecule_from_row(m, flags) for m in row["members"]]
        return row

    app.include_router(routes_library.router)
    app.include_router(routes_update.router)

    # ---- web UI (built frontend) -----------------------------------------
    if ui_dir is not None and (Path(ui_dir) / "index.html").exists():
        app.mount("/", StaticFiles(directory=ui_dir, html=True), name="ui")
    else:
        @app.get("/", response_class=HTMLResponse, include_in_schema=False)
        def ui_missing():
            return ("<!doctype html><title>vendorlib</title><p>The web UI has not been built. Run "
                    "<code>cd frontend &amp;&amp; npm install &amp;&amp; npm run build</code>, then restart "
                    "the server. The API is at <a href='/docs'>/docs</a>.</p>")

    return app
