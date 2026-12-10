"""Vendor-file uploads: storage, URL download, the detect-and-convert job, and apply.

Layout under data_root/uploads/<upload_id>/:
    raw/          files as received (never modified)
    extracted/    members of uploaded zip archives
    canonical/    converted files that vendors.yaml points at (versioned names, never rewritten,
                  because the S1 cache key is path + size + mtime)
    upload.json   status, detection, review sample, and what it was applied to
"""

from __future__ import annotations

import email.message
import fcntl
import ipaddress
import json
import os
import shutil
import socket
import tempfile
from contextlib import contextmanager
from pathlib import Path
from urllib.parse import unquote

import httpx

from . import __version__
from .chem import Standardizer
from .config import Config, VendorSpec, load_config
from .formats import FormatError, convert, detect, expand_zip, review, safe_filename, sniff_container, unique_name
from .jobs import JobCancelled, check_id
from .state import StateDB, new_run_id, now

MAX_FILES = 50
MAX_REDIRECTS = 5
DISK_RESERVE = 5 * 1024 ** 3
STATUSES = ("awaiting_files", "uploaded", "queued", "processing", "ready", "failed")
ACTIVE = ("queued", "processing")


# ---------------------------------------------------------------------------
# upload.json storage
# ---------------------------------------------------------------------------

def uploads_root(cfg: Config) -> Path:
    return cfg.data_root / "uploads"


def upload_dir(cfg: Config, upload_id: str) -> Path:
    return uploads_root(cfg) / check_id(upload_id)


def rel_to_root(cfg: Config, path: Path) -> str:
    return os.path.relpath(path, cfg.data_root)


@contextmanager
def _locked(d: Path):
    with open(d / ".lock", "a+") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        yield


def _write(d: Path, rec: dict) -> None:
    fd, tmp = tempfile.mkstemp(dir=d, prefix=".upload-", suffix=".json")
    with os.fdopen(fd, "w") as fh:
        json.dump(rec, fh, indent=1, default=str)
    os.replace(tmp, d / "upload.json")


def read(cfg: Config, upload_id: str) -> dict:
    """upload.json contents; KeyError if there is no such upload."""
    try:
        d = upload_dir(cfg, upload_id)
        return json.loads((d / "upload.json").read_text())
    except (ValueError, FileNotFoundError):
        raise KeyError(upload_id) from None


def update(cfg: Config, upload_id: str, fn) -> dict:
    """Read-modify-write upload.json under a per-upload file lock (API and job both write it)."""
    d = upload_dir(cfg, upload_id)
    with _locked(d):
        rec = json.loads((d / "upload.json").read_text())
        fn(rec)
        rec["updated_at"] = now()
        _write(d, rec)
    return rec


def list_all(cfg: Config) -> list[dict]:
    root = uploads_root(cfg)
    out = []
    if root.is_dir():
        for d in root.iterdir():
            try:
                out.append(read(cfg, d.name))
            except KeyError:
                continue
    return sorted(out, key=lambda r: r["created_at"], reverse=True)


def create(cfg: Config, vendor: str, new_vendor: bool, url: str | None, files: list[dict]) -> dict:
    """Make the upload folder. Files are then sent with PUT; a URL is fetched by the job."""
    if bool(url) == bool(files):
        raise ValueError("give either a download link or a list of files")
    if len(files) > MAX_FILES:
        raise ValueError(f"at most {MAX_FILES} files per upload")
    total = sum(f["size"] for f in files)
    if total > cfg.api.max_upload_bytes:
        raise OverflowError(f"the files total {total:,} bytes; the limit is {cfg.api.max_upload_bytes:,}")
    if url:
        _check_host(check_url(url))  # fail fast; the job checks again, also on redirects
    root = uploads_root(cfg)
    root.mkdir(parents=True, exist_ok=True)
    check_disk(root, total)
    upload_id = new_run_id()
    d = root / upload_id
    for sub in ("raw", "extracted", "canonical"):
        (d / sub).mkdir(parents=True)
    taken: set[str] = set()
    declared = [{"name": unique_name(safe_filename(f["name"]), taken), "original_name": f["name"][:255],
                 "size": f["size"], "received": False} for f in files]
    rec = {
        "upload_id": upload_id, "created_at": now(), "updated_at": now(),
        "vendor": vendor, "new_vendor": new_vendor,
        "source": {"type": "url", "url": url, "downloaded": False, "files": []} if url
        else {"type": "file", "files": declared},
        "status": "queued" if url else "awaiting_files",
        "job_id": None, "version": 0, "overrides": {}, "error": None,
        "inputs": [], "files": [], "format": None, "n_records": None, "applied": None,
    }
    _write(d, rec)
    return rec


def check_disk(path: Path, need: int) -> None:
    free = shutil.disk_usage(path).free
    if free < need + DISK_RESERVE:
        raise OSError(f"not enough disk space: {free / 1e9:.1f} GB free, {(need + DISK_RESERVE) / 1e9:.1f} GB needed")


def mark_received(cfg: Config, upload_id: str, name: str, size: int) -> dict:
    def fn(rec):
        for f in rec["source"]["files"]:
            if f["name"] == name:
                f["received"], f["size"] = True, size
        if all(f["received"] for f in rec["source"]["files"]):
            rec["status"] = "uploaded"
    return update(cfg, upload_id, fn)


# ---------------------------------------------------------------------------
# References (files that must not be deleted)
# ---------------------------------------------------------------------------

def referenced_files(cfg: Config, state: StateDB) -> dict[Path, str]:
    """Files used by vendors.yaml or by an active run's config snapshot -> who uses them."""
    out: dict[Path, str] = {}
    for v in cfg.vendors:
        for f in cfg.resolve_files(v):
            out.setdefault(f, f"vendor {v.name} in vendors.yaml")
    for run in state.active_runs():
        snap = run.get("config_snapshot")
        if not snap:
            continue
        try:
            c = Config.model_validate(snap)
        except ValueError:
            continue
        for v in c.vendors:
            for f in c.resolve_files(v):
                out.setdefault(f, f"active run {run['run_id']}")
    return out


def users_of(cfg: Config, state: StateDB, upload_id: str) -> list[str]:
    d = upload_dir(cfg, upload_id).resolve()
    return sorted({who for f, who in referenced_files(cfg, state).items() if d in f.parents})


# ---------------------------------------------------------------------------
# URL download
# ---------------------------------------------------------------------------

def _ip_ok(addr: str) -> bool:
    ip = ipaddress.ip_address(addr.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    # Private LAN addresses are allowed (a lab file server); local and special ranges are not.
    return not (ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved or ip.is_unspecified)


def check_url(url: str) -> httpx.URL:
    try:
        u = httpx.URL(url.strip())
    except Exception:
        raise ValueError("not a valid URL") from None
    if u.scheme not in ("http", "https"):
        raise ValueError("only http and https links are supported")
    if not u.host:
        raise ValueError("the link has no host name")
    return u


def _check_host(u: httpx.URL) -> None:
    port = u.port or (443 if u.scheme == "https" else 80)
    try:
        infos = socket.getaddrinfo(u.host, port, type=socket.SOCK_STREAM)
    except socket.gaierror:
        raise ValueError(f"cannot resolve host {u.host}") from None
    for info in infos:
        if not _ip_ok(info[4][0]):
            raise ValueError(f"{u.host} resolves to a local or reserved address ({info[4][0]}); refusing to fetch it")


def _peer_ok(resp: httpx.Response) -> None:
    """Re-check the address actually connected to (DNS can change between check and connect)."""
    stream = resp.extensions.get("network_stream")
    peer = stream.get_extra_info("server_addr") if stream is not None else None
    if peer and not _ip_ok(peer[0]):
        raise ValueError(f"connected to a local or reserved address ({peer[0]}); refusing to fetch it")


def _download_name(resp: httpx.Response, u: httpx.URL) -> str:
    cd = resp.headers.get("content-disposition")
    name = None
    if cd:
        msg = email.message.Message()
        msg["content-disposition"] = cd
        name = msg.get_filename()
    if not name:
        name = unquote(u.path.rstrip("/").rsplit("/", 1)[-1])
    return safe_filename(name or "download")


def download(url: str, dest: Path, max_bytes: int, progress=None, transport=None) -> Path:
    u = check_url(url)
    timeout = httpx.Timeout(30.0, read=300.0)
    headers = {"User-Agent": f"vendorlib/{__version__}"}
    with httpx.Client(follow_redirects=False, trust_env=False, timeout=timeout, headers=headers,
                      transport=transport) as client:
        for _ in range(MAX_REDIRECTS + 1):
            _check_host(u)  # every hop, so a redirect can't point at a local service
            resp = client.send(client.build_request("GET", u), stream=True)
            try:
                _peer_ok(resp)
                if resp.is_redirect:
                    if resp.next_request is None:
                        raise ValueError(f"redirect without a Location (HTTP {resp.status_code})")
                    u = check_url(str(resp.next_request.url))
                    continue
                if resp.status_code != 200:
                    raise ValueError(f"the server answered HTTP {resp.status_code}")
                if resp.headers.get("content-type", "").lower().startswith("text/html"):
                    raise ValueError("the link returned a web page, not a data file (it may need a login). "
                                     "Download it in the browser and upload the file instead.")
                total = int(resp.headers.get("content-length") or 0) or None
                if total and total > max_bytes:
                    raise OverflowError(f"the file is {total:,} bytes; the limit is {max_bytes:,}")
                check_disk(dest, total or 0)
                target = dest / _download_name(resp, u)
                tmp = target.with_name(target.name + ".part")
                n = 0
                try:
                    with open(tmp, "wb") as fh:
                        for chunk in resp.iter_bytes(1 << 20):
                            n += len(chunk)
                            if n > max_bytes:
                                raise OverflowError(f"the download exceeds the limit of {max_bytes:,} bytes")
                            fh.write(chunk)
                            if progress:
                                progress(n / total if total else 0.0, n)
                    os.replace(tmp, target)
                except BaseException:
                    tmp.unlink(missing_ok=True)
                    raise
                return target
            finally:
                resp.close()
    raise ValueError(f"more than {MAX_REDIRECTS} redirects")


# ---------------------------------------------------------------------------
# The processing job
# ---------------------------------------------------------------------------

def _inputs(cfg: Config, d: Path, rec: dict) -> list[dict]:
    """Files to detect: raw files, with zip archives replaced by their members (extracted once)."""
    if rec.get("inputs") and all((d / i["path"]).exists() for i in rec["inputs"]):
        return rec["inputs"]
    shutil.rmtree(d / "extracted", ignore_errors=True)
    (d / "extracted").mkdir()
    taken: set[str] = set()
    out = []
    for f in rec["source"]["files"]:
        path = d / "raw" / f["name"]
        try:
            container = sniff_container(path)
        except FormatError:
            container = None  # reported per file by detect()
        if container == "zip":
            for m in expand_zip(path, d / "extracted", cfg.api.max_upload_bytes, taken):
                out.append({"name": m.name, "path": f"extracted/{m.name}", "size": m.stat().st_size,
                            "archive": f["name"]})
        else:
            taken.add(f["name"])
            out.append({"name": f["name"], "path": f"raw/{f['name']}", "size": path.stat().st_size,
                        "archive": None})
    return out


def run_job(cfg: Config, config_path: Path, state: StateDB, job_id: str, params: dict) -> dict:
    upload_id = check_id(params["upload_id"])
    d = upload_dir(cfg, upload_id)
    rec = update(cfg, upload_id, lambda r: r.update(status="processing", error=None, job_id=job_id))
    overrides = rec.get("overrides") or {}
    version = rec["version"] + 1
    produced: list[Path] = []

    def prog(frac: float, msg: str) -> None:
        state.job_progress(job_id, min(max(frac, 0.0), 1.0), msg)

    try:
        base = 0.0
        if rec["source"]["type"] == "url" and not rec["source"]["downloaded"]:
            prog(0.0, "downloading")

            def dl(frac, n):
                prog(0.5 * frac, f"downloading: {n / 1e6:,.1f} MB" + (f" ({frac:.0%})" if frac else ""))
            path = download(rec["source"]["url"], d / "raw", cfg.api.max_upload_bytes, dl)
            size = path.stat().st_size

            def got(r):
                r["source"].update(downloaded=True, files=[{"name": path.name, "original_name": path.name,
                                                            "size": size, "received": True}])
            rec = update(cfg, upload_id, got)
            base = 0.5
        prog(base, "unpacking")
        inputs = _inputs(cfg, d, rec)
        rec = update(cfg, upload_id, lambda r: r.update(inputs=inputs))
        std = Standardizer(cfg.path(cfg.salts_file) if cfg.salts_file else None)
        total = max(sum(i["size"] for i in inputs), 1)
        done = 0
        taken: set[str] = set()
        results = []
        for i in inputs:
            span = (1.0 - base) * i["size"] / total
            start = base + (1.0 - base) * done / total
            prog(start, f"reading {i['name']}")
            res = {"input": i["name"], "archive": i["archive"], "size": i["size"],
                   "overrides": overrides.get(i["name"]) or {}, "detection": None, "error": None}
            try:
                det = detect(d / i["path"], res["overrides"])
                res["detection"] = det
                conv = convert(d / i["path"], det, d / "canonical", version,
                               lambda f, s=start, n=i["name"]: prog(s + 0.9 * span * f, f"converting {n}"),
                               taken)
                produced.append(d / "canonical" / conv["canonical"])
                res.update(conv, format=det["format"],
                           review=review(d / "canonical" / conv["canonical"], det["format"], std))
            except FormatError as e:
                res["error"] = str(e)
                res["detection"] = res["detection"] or e.detection
            results.append(res)
            done += i["size"]
        failed = [r for r in results if r["error"]]
        formats = {r["format"] for r in results if not r["error"]}
        fmt = formats.pop() if len(formats) == 1 else ("mixed" if formats else None)
        n_records = sum(r.get("n_records", 0) for r in results)
        if failed:
            for p in produced:
                p.unlink(missing_ok=True)
            produced.clear()
            msg = (f"{failed[0]['input']}: {failed[0]['error']}" if len(results) == 1
                   else f"{len(failed)} of {len(results)} files could not be read")

            def fail(r):
                r.update(status="failed", error=msg, files=results, format=fmt, n_records=None)
            update(cfg, upload_id, fail)
            raise FormatError(msg)

        def ok(r):
            r.update(status="ready", error=None, version=version, files=results, format=fmt,
                     n_records=n_records, processed_at=now())
        update(cfg, upload_id, ok)
        _prune(cfg, config_path, upload_id, {p.name for p in produced})
        return {"upload_id": upload_id, "version": version, "files": len(results),
                "n_records": n_records, "format": fmt}
    except FormatError:
        raise
    except BaseException as e:
        for p in produced:
            p.unlink(missing_ok=True)
        msg = "cancelled" if isinstance(e, (JobCancelled, KeyboardInterrupt)) else str(e) or type(e).__name__
        update(cfg, upload_id, lambda r: r.update(status="failed", error=msg[:2000]))
        raise


def _prune(cfg: Config, config_path: Path, upload_id: str, keep: set[str]) -> None:
    """Delete canonical files of older versions unless vendors.yaml or an active run uses them."""
    d = upload_dir(cfg, upload_id) / "canonical"
    fresh = load_config(config_path)  # re-read: the user may have applied a version meanwhile
    state = StateDB(cfg.state_db)
    try:
        used = referenced_files(fresh, state)
    finally:
        state.close()
    for f in d.iterdir():
        if f.name not in keep and f.resolve() not in used:
            f.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Apply
# ---------------------------------------------------------------------------

def build_spec(cfg: Config, rec: dict, enabled: bool = True) -> VendorSpec:
    """The VendorSpec that points a vendor at this upload's canonical files."""
    if rec["status"] != "ready":
        raise ValueError(f"the upload is not ready (status: {rec['status']})")
    if rec["format"] == "mixed":
        raise ValueError("this upload mixes SDF and table files; apply them as separate uploads")
    d = upload_dir(cfg, rec["upload_id"]) / "canonical"
    files = [rel_to_root(cfg, d / f["canonical"]) for f in rec["files"]]
    if rec["format"] == "sdf":
        return VendorSpec(name=rec["vendor"], format="sdf", files=files, enabled=enabled)
    return VendorSpec(name=rec["vendor"], format="table", files=files, delimiter="\t", header=True,
                      smiles_column="smiles", enabled=enabled)
