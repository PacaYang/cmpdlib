"""Library endpoints for the UI on a small published build: count, paging, export, SMARTS scans."""

import csv
import io
import os
import sqlite3
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest
from fastapi.testclient import TestClient
from rdkit import Chem

from conftest import wait_for, write_library
from vendorlib import db as dbmod
from vendorlib.api.app import create_app
from vendorlib.config import load_config
from vendorlib.jobs import cancel_process
from vendorlib.state import StateDB


@pytest.fixture
def client(tiny_library):
    cfg_path, db, smiles = tiny_library
    return TestClient(create_app(cfg_path, ui_dir=None), base_url="http://127.0.0.1")


def _rows(db, sql="SELECT * FROM molecules", args=()):
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(sql, args)]
    finally:
        conn.close()


def _page_all(client, path, params, limit=7):
    out, after = [], 0
    while True:
        page = client.get(path, params={**params, "after_id": after, "limit": limit}).json()
        out += page["items"]
        if page["next_after_id"] is None:
            return out
        after = page["next_after_id"]


FILTERS = [{}, {"mw_min": 150, "mw_max": 300}, {"logp_max": 2, "exclude": "pains,Cl_count"},
           {"require": "epoxide"}, {"vendors": "VendA,VendB", "vendor_mode": "all", "centroids_only": True}]


@pytest.mark.parametrize("params", FILTERS)
def test_count_matches_paging_and_export(client, tiny_library, params):
    count = client.get("/api/v1/molecules/count", params=params).json()
    items = _page_all(client, "/api/v1/molecules", params)
    assert count["n"] == len(items) and count["n_centroids"] == sum(m["is_centroid"] for m in items)
    ids = [m["id"] for m in items]
    assert ids == sorted(ids)

    r = client.get("/api/v1/molecules/export.csv", params=params)
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
    assert 'filename="vendorlib_tiny-build_' in r.headers["content-disposition"]
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert [int(x["id"]) for x in rows] == ids
    assert "vendor_mask" not in rows[0] if rows else True
    db_cols = [c for c in _rows(tiny_library[1], "PRAGMA table_info(molecules)") if c["name"] != "vendor_mask"]
    assert list(csv.reader(io.StringIO(r.text)))[0] == [c["name"] for c in db_cols]


def test_count_route_not_taken_by_molecule_id(client):
    assert client.get("/api/v1/molecules/count").status_code == 200
    assert client.get("/api/v1/molecules/1").json()["id"] == 1
    assert client.get("/api/v1/molecules/abc").status_code == 404
    assert client.get("/api/v1/clusters/0").json()["cluster_id"] == 0


def test_filter_errors(client):
    assert client.get("/api/v1/molecules/count", params={"exclude": "x; DROP TABLE molecules"}).status_code == 400
    assert client.get("/api/v1/molecules/export.csv", params={"vendors": "Nobody"}).status_code == 400
    assert client.get("/api/v1/molecules", params={"require": "nope"}).json()["detail"] == "unknown filter 'nope'"


def test_broad_range_uses_rowid_order(tiny_library, monkeypatch):
    """Broad MW ranges must page in id order instead of sorting the range from the index."""
    monkeypatch.setattr(dbmod, "INDEX_RANGE_MAX_ROWS", 10)
    lib = dbmod.Library(tiny_library[1])
    where, args = lib.where(mw_min=0, mw_max=1000)
    assert where[0].startswith("+mw")
    plan = " ".join(r[3] for r in lib.conn.execute(
        f"EXPLAIN QUERY PLAN SELECT * FROM molecules WHERE id > 0 AND {' AND '.join(where)} ORDER BY id LIMIT 48",
        args))
    assert "PRIMARY KEY" in plan and "TEMP B-TREE" not in plan


def test_library_is_safe_across_threads(tiny_library):
    """The UI sends several requests at once. Regression: concurrent first MW/logP requests shared
    one SQLite connection, corrupted the row count of the range sample and cached it as None, so
    every later MW or logP filter failed with a TypeError."""
    db, smiles = tiny_library[1], tiny_library[2]
    for _ in range(3):
        lib = dbmod.Library(db)
        n = 16
        barrier = threading.Barrier(n)

        def call(k):
            barrier.wait()
            for _ in range(40):
                if k % 4 == 0:
                    lib.where(mw_min=100, mw_max=400, logp_max=3)
                elif k % 4 == 1:
                    assert len(lib.query_molecules(limit=20, mw_min=100)) == 20
                elif k % 4 == 2:
                    assert lib.count(mw_max=1000)["n"] == len(smiles)
                else:
                    assert lib.filters() and lib.vendors() and lib.get_molecule(1)["id"] == 1

        with ThreadPoolExecutor(n) as ex:
            list(ex.map(call, range(n)))  # re-raises the first error from any thread
        assert lib._sample_total == len(smiles)
        lib.close()


def test_libraries_and_handle_cache(tiny_library):
    cfg_path, db, smiles = tiny_library
    app = create_app(cfg_path, ui_dir=None)
    c = TestClient(app, base_url="http://127.0.0.1")
    slots = {x["slot"]: x for x in c.get("/api/v1/libraries").json()}
    assert slots["full"]["molecules"] == len(smiles) and slots["subset"]["available"]
    st = app.state.vendorlib
    full, sub = st.library(False), st.library(True)
    assert full.conn.execute("SELECT 1").fetchone()  # opening the subset did not close the full handle
    cfg = load_config(cfg_path)
    link = cfg.output / "library.db"
    handles = [full]
    for k in (2, 3):  # publish two newer builds: the newest two stay open, the oldest is closed
        new = db.parent.parent / f"b{k}" / "library.db"
        write_library(new, smiles[:50], cfg.path(cfg.filters_csv), run_id=f"b{k}")
        tmp = link.with_name("tmp.db")
        os.symlink(new, tmp)
        os.replace(tmp, link)
        handles.append(st.library(False))
    assert handles[2].conn.execute("SELECT 1").fetchone() and handles[1].conn.execute("SELECT 1").fetchone()
    with pytest.raises(sqlite3.ProgrammingError):
        handles[0].conn.execute("SELECT 1")
    assert sub.conn.execute("SELECT count(*) FROM molecules").fetchone()[0] == len(smiles)


def test_depict_and_validate(client):
    r = client.get("/api/v1/depict.svg", params={"smiles": "c1ccccc1O"})
    assert r.status_code == 200 and r.headers["content-type"] == "image/svg+xml"
    assert "max-age" in r.headers["cache-control"] and "<svg" in r.text
    assert client.get("/api/v1/depict.svg", params={"smarts": "[N+](=O)[O-]"}).status_code == 200
    assert client.get("/api/v1/depict.svg", params={"smiles": "c1cc"}).status_code == 400
    assert client.get("/api/v1/depict.svg").status_code == 400
    assert client.get("/api/v1/smarts/validate", params={"smarts": "[Cl,Br]"}).json()["valid"]
    assert not client.get("/api/v1/smarts/validate", params={"smarts": "c1ccc("}).json()["valid"]


def _brute(db, sql_where, patterns):
    rows = _rows(db, f"SELECT id, smiles, is_centroid FROM molecules WHERE {sql_where} ORDER BY id")
    pats = [(Chem.MolFromSmarts(p), mode == "require") for p, mode in patterns]
    return [r for r in rows if all(Chem.MolFromSmiles(r["smiles"]).HasSubstructMatch(p) == want for p, want in pats)]


def test_smarts_scan_matches_bruteforce(client, tiny_library):
    db = tiny_library[1]
    body = {"filters": {"mw_max": 320, "exclude": ["pains"]},
            "smarts": [{"pattern": "c1ccccc1", "mode": "require"}, {"pattern": "[Cl,Br,I]", "mode": "exclude"}]}
    r = client.post("/api/v1/queries", json=body)
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    job = wait_for(lambda: client.get(f"/api/v1/jobs/{job_id}").json(),
                   lambda j: j["status"] in ("done", "failed", "cancelled"))
    assert job["status"] == "done", client.get(f"/api/v1/jobs/{job_id}/log").text
    expect = _brute(db, "mw <= 320 AND pains = 0", [("c1ccccc1", "require"), ("[Cl,Br,I]", "exclude")])
    assert expect and job["result"]["n_matched"] == len(expect)
    assert job["result"]["n_candidates"] == len(_rows(db, "SELECT id FROM molecules WHERE mw <= 320 AND pains = 0"))
    got = _page_all(client, f"/api/v1/queries/{job_id}/molecules", {}, limit=5)
    assert [m["id"] for m in got] == [r["id"] for r in expect]
    cent = _page_all(client, f"/api/v1/queries/{job_id}/molecules", {"centroids": True}, limit=5)
    assert [m["id"] for m in cent] == [r["id"] for r in expect if r["is_centroid"]]
    assert job["result"]["n_centroids"] == len(cent)
    rows = list(csv.DictReader(io.StringIO(client.get(f"/api/v1/queries/{job_id}/export.csv").text)))
    assert [int(x["id"]) for x in rows] == [r["id"] for r in expect]
    assert client.post(f"/api/v1/jobs/{job_id}/cancel").status_code == 409  # already done


def test_smarts_scan_validation(client):
    bad = client.post("/api/v1/queries", json={"smarts": [{"pattern": "c1ccc(", "mode": "exclude"}]})
    assert bad.status_code == 400 and "invalid SMARTS" in bad.json()["detail"]
    assert client.post("/api/v1/queries", json={"smarts": []}).status_code == 422
    assert client.post("/api/v1/queries", json={"smarts": [{"pattern": "C", "mode": "drop"}]}).status_code == 422
    assert client.post("/api/v1/queries", json={"smarts": [{"pattern": "C"}],
                                                "filters": {"exclude": ["nope"]}}).status_code == 400
    assert client.get("/api/v1/queries/20990101-000000-abcd/molecules").status_code == 404
    assert client.get("/api/v1/queries/../../etc/molecules").status_code == 404


def test_smarts_scan_cancel(client):
    job_id = client.post("/api/v1/queries", json={"smarts": [{"pattern": "[#6]"}]}).json()["job_id"]
    wait_for(lambda: client.get(f"/api/v1/jobs/{job_id}").json(), lambda j: j["status"] != "queued", timeout=60)
    client.post(f"/api/v1/jobs/{job_id}/cancel")
    final = wait_for(lambda: client.get(f"/api/v1/jobs/{job_id}").json(),
                     lambda j: j["status"] in ("done", "failed", "cancelled"))
    assert final["status"] in ("cancelled", "done"), final  # the tiny scan may finish first


def test_cancel_refuses_foreign_pid(tiny_library):
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"], start_new_session=True)
    try:
        assert cancel_process(proc.pid) is False
        assert proc.poll() is None
    finally:
        proc.kill()
        proc.wait()
    cfg = load_config(tiny_library[0])
    st = StateDB(cfg.state_db)
    st.create_job("20990101-000000-abcd", "smarts", {})
    st.update_job("20990101-000000-abcd", status="running", pid=proc.pid)  # dead pid
    st.close()
    c = TestClient(create_app(tiny_library[0], ui_dir=None), base_url="http://127.0.0.1")
    assert c.post("/api/v1/jobs/20990101-000000-abcd/cancel").status_code == 409  # reaped as failed
    assert c.get("/api/v1/jobs/20990101-000000-abcd").json()["status"] == "failed"


def test_host_and_origin_checks(tiny_library):
    app = create_app(tiny_library[0], ui_dir=None)
    c = TestClient(app, base_url="http://127.0.0.1")
    body = {"smarts": [{"pattern": "C"}]}
    assert c.post("/api/v1/queries", json=body, headers={"Origin": "http://evil.example"}).status_code == 403
    assert c.post("/api/v1/queries", json=body, headers={"Origin": "null"}).status_code == 403
    assert c.post("/api/v1/queries", json=body, headers={"Origin": "http://127.0.0.1"}).status_code == 202
    assert c.get("/api/v1/health", headers={"Origin": "http://evil.example"}).status_code == 200
    assert TestClient(app, base_url="http://evil.example").get("/api/v1/health").status_code == 400
    assert TestClient(app, base_url="http://localhost:5173").get("/api/v1/health").status_code == 200


def test_ui_mount(tiny_library, tmp_path):
    dist = tmp_path / "dist"
    dist.mkdir()
    (dist / "index.html").write_text("<!doctype html><title>ui</title>")
    c = TestClient(create_app(tiny_library[0], ui_dir=dist), base_url="http://127.0.0.1")
    assert "<title>ui</title>" in c.get("/").text
    assert c.get("/api/v1/health").json()["ok"] and c.get("/docs").status_code == 200
    missing = TestClient(create_app(tiny_library[0], ui_dir=tmp_path / "nope"), base_url="http://127.0.0.1")
    assert "npm run build" in missing.get("/").text
