"""Vendor updates through the API: upload a file or give a link, detect and convert, review, apply, plan."""

import asyncio
import gzip
import io
import socket
import zipfile
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from conftest import mol_sdf, wait_for
from vendorlib import uploads
from vendorlib.api.app import create_app
from vendorlib.config import load_config, save_config
from vendorlib.runner import Runner
from vendorlib.state import StateDB

SMILES = ["CCN(CC)CCOC(=O)c1ccc(N)cc1", "C[C@H](N)C(=O)Oc1ccccc1", "C1OC1c1ccccc1",
          "O=C1C=CC(=O)N1c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "Clc1ccc(Br)cc1F",
          "CCN(CC)CCOC(=O)c1ccc(N)cc1.Cl", "c1ccc2[nH]ccc2c1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
          "OC(=O)CCc1ccccc1", "N#Cc1ccncc1", "COc1ccc(CCN)cc1"]
SMI = "".join(f"{s}\tV{k}\n" for k, s in enumerate(SMILES))


@pytest.fixture
def api(mini_project):
    app = create_app(mini_project, ui_dir=None)
    return TestClient(app, base_url="http://127.0.0.1"), mini_project, app


def wait_ready(client, upload_id):
    return wait_for(lambda: client.get(f"/api/v1/uploads/{upload_id}").json(),
                    lambda u: u["status"] in ("ready", "failed"), timeout=120)


def upload(client, vendor, files: dict[str, bytes], new_vendor=False):
    """Create an upload, PUT every file, wait for processing; returns the final record."""
    r = client.post("/api/v1/uploads", json={"vendor": vendor, "new_vendor": new_vendor,
                                             "files": [{"name": n, "size": len(d)} for n, d in files.items()]})
    assert r.status_code == 201, r.text
    rec = r.json()
    assert rec["status"] == "awaiting_files"
    for entry, data in zip(rec["source"]["files"], files.values()):
        r = client.put(f"/api/v1/uploads/{rec['upload_id']}/files/{entry['name']}", content=data,
                       headers={"content-type": "application/octet-stream"})
        assert r.status_code == 200, r.text
    return wait_ready(client, rec["upload_id"])


def test_new_vendor_from_csv_apply_and_plan(api):
    client, cfg_path, _ = api
    Runner(load_config(cfg_path), run_id="pre", until="s1").run()  # cache S1 of the existing vendors
    text = "id,name,SMILES\n" + "".join(f'{k},"Name, {k}",{s}\n' for k, s in enumerate(SMILES)) + '99,"empty",\n'
    rec = upload(client, "VendD", {"My Order (1).csv": text.encode()}, new_vendor=True)
    assert rec["status"] == "ready", rec
    assert rec["source"]["files"][0]["name"] == "My_Order_1_.csv"
    f = rec["files"][0]
    det = f["detection"]
    assert (det["delimiter"], det["header"], det["smiles_column"]) == ("comma", True, 2)
    assert f["canonical"] == "My_Order_1_.v1.tsv.gz"
    assert f["n_records"] == len(SMILES) + 1 and f["n_empty_smiles"] == 1
    assert f["review"]["reject_reasons"] == {"missing_smiles": 1}
    assert f["review"]["clean_actions"]["desalted"] == 1
    uid = rec["upload_id"]

    r = client.post(f"/api/v1/uploads/{uid}/apply")
    assert r.status_code == 200, r.text
    assert r.json()["applied"]["replaced"] is None
    spec = load_config(cfg_path).vendor("VendD")
    assert (spec.format, spec.delimiter, spec.header, spec.smiles_column) == ("table", "\t", True, "smiles")
    assert spec.files == [f"uploads/{uid}/canonical/My_Order_1_.v1.tsv.gz"]
    assert list((cfg_path.parent / "backups").glob("vendors-*.yaml"))
    assert client.post(f"/api/v1/uploads/{uid}/apply").status_code == 409  # already applied

    plan = client.get("/api/v1/plan").json()
    assert plan["vendors_to_ingest"] == ["VendD"] and plan["gpu"] and not plan["up_to_date"]
    assert {s["stage"] for s in plan["stages"] if s["cached"]} == {"s1:VendA", "s1:VendB", "s1:VendC"}
    vendors = client.get("/api/v1/vendors").json()
    assert vendors[-1]["name"] == "VendD" and vendors[-1]["resolved_files"] == spec.files
    assert client.get(f"/api/v1/uploads/{uid}").json()["used_by"] == ["vendor VendD in vendors.yaml"]
    assert client.delete(f"/api/v1/uploads/{uid}").status_code == 409
    assert [u["upload_id"] for u in client.get("/api/v1/uploads").json()] == [uid]


def test_replace_keeps_position_and_enabled(api):
    client, cfg_path, _ = api
    vb = client.get("/api/v1/vendors").json()[1]
    body = {k: vb[k] for k in ("name", "format", "files", "delimiter", "header", "smiles_column")}
    assert client.put("/api/v1/vendors/VendB", json={**body, "enabled": False}).status_code == 200
    rec = upload(client, "VendB", {"release_2027.sdf.gz": gzip.compress(mol_sdf(SMILES).encode())})
    assert rec["status"] == "ready" and rec["format"] == "sdf" and rec["n_records"] == len(SMILES)
    assert rec["files"][0]["canonical"] == "release_2027.v1.sdf.gz"
    assert rec["files"][0]["review"]["ok"] == len(SMILES)
    assert client.post(f"/api/v1/uploads/{rec['upload_id']}/apply").status_code == 200
    vendors = load_config(cfg_path).vendors
    assert [v.name for v in vendors] == ["VendA", "VendB", "VendC"]
    assert vendors[1].format == "sdf" and vendors[1].enabled is False
    applied = client.get(f"/api/v1/uploads/{rec['upload_id']}").json()["applied"]
    assert applied["replaced"]["format"] == "table" and applied["version"] == 1


def test_reprocess_with_override_makes_new_versions(api):
    client, cfg_path, _ = api
    text = "".join(f"{a}\t{b}\n" for a, b in zip(SMILES, SMILES[::-1]))  # two SMILES columns, no header
    rec = upload(client, "VendC", {"two.tsv": text.encode()})
    uid = rec["upload_id"]
    first = rec["files"][0]["detection"]["smiles_column"]  # both columns parse; either is a valid pick
    other = 1 - first
    canon = load_config(cfg_path).data_root / "uploads" / uid / "canonical"

    r = client.post(f"/api/v1/uploads/{uid}/process", json={"overrides": {"two.tsv": {"smiles_column": other}}})
    assert r.status_code == 202 and r.json()["status"] == "queued"
    rec = wait_ready(client, uid)
    assert rec["version"] == 2 and rec["files"][0]["detection"]["smiles_column"] == other
    assert sorted(p.name for p in canon.iterdir()) == ["two.v2.tsv.gz"]  # unapplied v1 removed
    with gzip.open(canon / "two.v2.tsv.gz", "rt") as fh:
        assert fh.read().splitlines()[1] == f"{(SMILES, SMILES[::-1])[other][0]}\tline 1"
    assert client.post(f"/api/v1/uploads/{uid}/apply").status_code == 200

    client.post(f"/api/v1/uploads/{uid}/process", json={"overrides": {"two.tsv": {"smiles_column": first}}})
    rec = wait_ready(client, uid)
    assert rec["version"] == 3
    assert sorted(p.name for p in canon.iterdir()) == ["two.v2.tsv.gz", "two.v3.tsv.gz"]  # v2 is in use
    assert load_config(cfg_path).vendor("VendC").files[0].endswith("two.v2.tsv.gz")
    bad = [{"nope.tsv": {}}, {"two.tsv": {"delimiter": "x"}}, {"two.tsv": {"color": 1}}]
    for o in bad:
        assert client.post(f"/api/v1/uploads/{uid}/process", json={"overrides": o}).status_code == 400


def test_upload_requests_rejected(api):
    client, cfg_path, _ = api

    def post(**body):
        return client.post("/api/v1/uploads", json=body)
    one = [{"name": "a.smi", "size": 3}]
    assert post(vendor="Nobody", files=one).status_code == 404
    assert post(vendor="VendA", new_vendor=True, files=one).status_code == 409
    assert post(vendor="VendA").status_code == 400
    assert post(vendor="VendA", url="https://example.com/a", files=one).status_code == 400
    assert post(vendor="bad name!", new_vendor=True, files=one).status_code == 422
    assert client.get("/api/v1/uploads/..%2F..%2Fetc").status_code == 404
    assert client.get("/api/v1/uploads/20990101-000000-abcd").status_code == 404

    cfg = load_config(cfg_path)
    cfg.api.max_upload_bytes = 100
    save_config(cfg, cfg_path)
    assert post(vendor="VendA", files=[{"name": "a.smi", "size": 101}]).status_code == 413
    a, b = b"CCO x\nCCN\n", b"CCCl\n"
    rec = post(vendor="VendA", files=[{"name": "a.smi", "size": len(a)}, {"name": "b.smi", "size": len(b)}]).json()
    uid = rec["upload_id"]

    def put(name, data):
        return client.put(f"/api/v1/uploads/{uid}/files/{name}", content=data)
    assert put("a.smi", a[:-2]).status_code == 400  # shorter than declared
    assert put("zzz.smi", a).status_code == 404
    assert client.post(f"/api/v1/uploads/{uid}/process").status_code == 409  # files missing
    assert put("a.smi", a).status_code == 200
    assert put("a.smi", a).status_code == 409
    raw = cfg.data_root / "uploads" / uid / "raw"
    assert sorted(p.name for p in raw.iterdir()) == ["a.smi"]
    assert put("b.smi", b).json()["status"] in ("queued", "processing", "ready")
    assert wait_ready(client, uid)["n_records"] == 3


def test_unreadable_file_fails_with_reason(api):
    client, _, _ = api
    rec = upload(client, "VendA", {"junk.bin": bytes(range(256)) * 4})
    assert rec["status"] == "failed" and "binary" in rec["error"]
    assert rec["files"][0]["error"] and not rec["n_records"]
    assert client.post(f"/api/v1/uploads/{rec['upload_id']}/apply").status_code == 409
    assert client.delete(f"/api/v1/uploads/{rec['upload_id']}").status_code == 204
    assert client.get(f"/api/v1/uploads/{rec['upload_id']}").status_code == 404


def test_zip_xlsx_and_mixed(api):
    client, cfg_path, _ = api
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("part1.smi", "".join(f"{s} A{k}\n" for k, s in enumerate(SMILES[:6])))
        z.writestr("sub/part2.smi", "".join(f"{s} B{k}\n" for k, s in enumerate(SMILES[6:])))
        z.writestr("__MACOSX/._part1.smi", "junk")
    rec = upload(client, "VendC", {"bundle.zip": buf.getvalue()})
    assert rec["status"] == "ready", rec
    assert [f["input"] for f in rec["files"]] == ["part1.smi", "part2.smi"]
    assert all(f["archive"] == "bundle.zip" for f in rec["files"]) and rec["n_records"] == len(SMILES)
    assert client.post(f"/api/v1/uploads/{rec['upload_id']}/apply").status_code == 200
    assert [Path(f).name for f in load_config(cfg_path).vendor("VendC").files] == ["part1.v1.tsv.gz",
                                                                                   "part2.v1.tsv.gz"]

    import openpyxl
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Cat#", "Structure"])
    for k, s in enumerate(SMILES):
        ws.append([f"X{k}", s])
    x = io.BytesIO()
    wb.save(x)
    rec = upload(client, "VendX", {"order.xlsx": x.getvalue()}, new_vendor=True)
    assert rec["status"] == "ready", rec
    assert rec["files"][0]["detection"]["smiles_column"] == 1 and rec["files"][0]["review"]["ok"] == len(SMILES)

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("a.sdf", mol_sdf(SMILES[:3]))
        z.writestr("b.smi", "CCO x\nCCN y\n")
    rec = upload(client, "VendA", {"mixed.zip": buf.getvalue()})
    assert rec["status"] == "ready" and rec["format"] == "mixed"
    r = client.post(f"/api/v1/uploads/{rec['upload_id']}/apply")
    assert r.status_code == 409 and "separate uploads" in r.json()["detail"]


def test_put_disconnect_leaves_no_partial_file(api):
    client, cfg_path, app = api
    rec = client.post("/api/v1/uploads", json={"vendor": "VendA", "files": [{"name": "big.smi", "size": 1000}]}).json()
    uid = rec["upload_id"]
    messages = [{"type": "http.request", "body": b"C" * 100, "more_body": True}, {"type": "http.disconnect"}]

    async def receive():
        return messages.pop(0) if messages else {"type": "http.disconnect"}

    async def send(message):
        pass
    path = f"/api/v1/uploads/{uid}/files/big.smi"
    scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "PUT",
             "scheme": "http", "path": path, "raw_path": path.encode(), "root_path": "", "query_string": b"",
             "headers": [(b"host", b"127.0.0.1"), (b"content-length", b"1000")],
             "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 80)}
    asyncio.run(app(scope, receive, send))
    raw = load_config(cfg_path).data_root / "uploads" / uid / "raw"
    assert list(raw.iterdir()) == []
    rec = client.get(f"/api/v1/uploads/{uid}").json()
    assert rec["status"] == "awaiting_files" and not rec["source"]["files"][0]["received"]
    assert client.put(path, content=b"C" * 999 + b"\n").status_code == 200  # can be sent again


# ---- download links ---------------------------------------------------------------

@pytest.mark.parametrize("url", [
    "file:///etc/passwd", "ftp://example.com/a", "http://127.0.0.1:8000/x", "http://localhost/x",
    "http://0.0.0.0/x", "http://[::ffff:127.0.0.1]/x", "http://[::1]/x",
    "http://169.254.169.254/latest/meta-data", "not a url"])
def test_url_guard_on_create(api, url):
    client, _, _ = api
    r = client.post("/api/v1/uploads", json={"vendor": "VendA", "url": url})
    assert r.status_code == 400, r.text


HOSTS = {"files.vendor.example": "93.184.216.34", "cdn.vendor.example": "151.101.1.1",
         "intranet.example": "127.0.0.1", "meta.example": "169.254.169.254"}


@pytest.fixture
def fake_dns(monkeypatch):
    real = socket.getaddrinfo

    def fake(host, port, *args, **kwargs):
        if host in HOSTS:
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (HOSTS[host], port))]
        return real(host, port, *args, **kwargs)
    monkeypatch.setattr(uploads.socket, "getaddrinfo", fake)


def _transport():
    def endless():
        for _ in range(5):
            yield b"C" * 600

    def handler(req):
        p = f"{req.url.host}{req.url.path}"
        redirects = {"files.vendor.example/latest": "https://cdn.vendor.example/dl/abc123",
                     "files.vendor.example/sneaky": "http://intranet.example/admin",
                     "files.vendor.example/meta": "http://meta.example/x",
                     "files.vendor.example/ftp": "ftp://files.vendor.example/a",
                     "files.vendor.example/loop": "https://files.vendor.example/loop"}
        if p in redirects:
            return httpx.Response(302, headers={"Location": redirects[p]})
        if p == "cdn.vendor.example/dl/abc123":
            return httpx.Response(200, content=gzip.compress(SMI.encode()),
                                  headers={"Content-Disposition": 'attachment; filename="lib 2027.smi.gz"'})
        if p == "files.vendor.example/login":
            return httpx.Response(200, headers={"content-type": "text/html; charset=utf-8"}, content=b"<html>")
        if p == "files.vendor.example/huge":
            return httpx.Response(200, headers={"content-length": str(10 ** 12)})
        if p == "files.vendor.example/endless":
            return httpx.Response(200, content=endless())
        return httpx.Response(404)
    return httpx.MockTransport(handler)


def test_download(tmp_path, fake_dns):
    t = _transport()
    p = uploads.download("https://files.vendor.example/latest", tmp_path, 10 ** 6, transport=t)
    assert p.name == "lib_2027.smi.gz" and gzip.decompress(p.read_bytes()).decode() == SMI
    for path, exc, msg in [("sneaky", ValueError, "local or reserved"), ("meta", ValueError, "local or reserved"),
                           ("ftp", ValueError, "http and https"), ("login", ValueError, "web page"),
                           ("huge", OverflowError, "limit"), ("endless", OverflowError, "limit"),
                           ("loop", ValueError, "redirects"), ("missing", ValueError, "HTTP 404")]:
        with pytest.raises(exc, match=msg):
            uploads.download(f"https://files.vendor.example/{path}", tmp_path, 1000, transport=t)
    assert sorted(f.name for f in tmp_path.iterdir()) == ["lib_2027.smi.gz"]  # no .part files left


def test_url_upload_job(mini_project, fake_dns, monkeypatch):
    t = _transport()
    real = uploads.download
    monkeypatch.setattr(uploads, "download",
                        lambda url, dest, mx, progress=None: real(url, dest, mx, progress, transport=t))
    cfg = load_config(mini_project)
    rec = uploads.create(cfg, "VendC", False, "https://files.vendor.example/latest", [])
    assert rec["status"] == "queued"
    job_id = "20990101-000000-0001"
    state = StateDB(cfg.state_db)
    state.create_job(job_id, "upload", {"upload_id": rec["upload_id"]})
    result = uploads.run_job(cfg, mini_project, state, job_id, {"upload_id": rec["upload_id"]})
    state.close()
    rec = uploads.read(cfg, rec["upload_id"])
    assert rec["status"] == "ready" and rec["source"]["downloaded"]
    assert rec["source"]["files"][0]["name"] == "lib_2027.smi.gz"
    assert result["n_records"] == len(SMILES) and rec["files"][0]["detection"]["container"] == "gzip"
