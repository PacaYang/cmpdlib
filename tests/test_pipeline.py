"""End-to-end build on three tiny vendors, then the API on top of it."""

import sqlite3

import pytest
from fastapi.testclient import TestClient

from conftest import needs_cuda
from vendorlib.api.app import create_app
from vendorlib.chem import Standardizer
from vendorlib.config import load_config
from vendorlib.runner import Runner
from vendorlib.verify import verify

pytestmark = needs_cuda


@pytest.fixture
def built(mini_project):
    cfg = load_config(mini_project)
    result = Runner(cfg, run_id="test-run").run()
    return mini_project, cfg, result


def test_build_contents(built):
    _, cfg, result = built
    db = sqlite3.connect(result["output_db"])
    db.row_factory = sqlite3.Row
    rows = {r["smiles"]: dict(r) for r in db.execute("SELECT * FROM molecules")}
    std = Standardizer()

    def row(smiles):
        return rows[std.from_smiles(smiles)[0]]

    procaine = row("CCN(CC)CCOC(=O)c1ccc(N)cc1")       # VendA free base + VendB HCl salt
    assert procaine["vendors"] == "VendA|VendB"
    aspirin = row("CC(=O)Oc1ccccc1C(=O)O")             # VendB acid + VendC sodium salt
    assert aspirin["vendors"] == "VendB|VendC"

    # (S) and (R) esters have identical FPs: one survives, the other is a merged member
    s_ester, r_ester = (std.from_smiles(x)[0] for x in ("C[C@H](N)C(=O)Oc1ccccc1", "C[C@@H](N)C(=O)Oc1ccccc1"))
    esters = [r for s, r in rows.items() if s in (s_ester, r_ester)]
    assert len(esters) == 1 and esters[0]["n_merged"] == 1
    assert esters[0]["vendors"] == "VendA|VendB"
    members = db.execute("SELECT smiles, vendors FROM merged_members").fetchall()
    assert len(members) == 1
    assert members[0][1] == ("VendB" if members[0][0] == r_ester else "VendA")

    assert row("C1OC1c1ccccc1")["epoxide"] == 1
    assert row("O=C1C=CC(=O)N1c1ccccc1")["maleimide"] == 1
    assert row("CC(=O)C=C")["vinyl_ketone"] == 1
    halo = row("Clc1ccc(Br)cc1F")
    assert (halo["F_count"], halo["Cl_count"], halo["Br_count"]) == (1, 1, 1)

    reasons = dict(db.execute(
        "SELECT json_each.key, json_each.value FROM stats, json_each(json_extract(stats.value, '$.VendB.reject_reasons'))"
        " WHERE stats.key = 'ingest'").fetchall())
    assert reasons == {"parse_error": 1, "inorganic": 1}
    vend = {r["name"]: dict(r) for r in db.execute("SELECT * FROM vendors")}
    assert vend["VendC"]["n_records"] == 3   # blank line not counted

    report = verify(cfg, n_check=20)
    assert report["ok"], report


def test_cache_and_force(built):
    _, cfg, first = built
    again = Runner(cfg, run_id="test-run-2").run()
    assert again["keys"] == first["keys"]
    from vendorlib.state import StateDB
    st = StateDB(cfg.state_db)
    stages = {s["stage"]: s["status"] for s in st.get_run("test-run-2")["stages"]}
    assert set(stages.values()) == {"cached"}
    # editing filter.csv only invalidates props + export
    fcsv = cfg.path(cfg.filters_csv)
    fcsv.write_text(fcsv.read_text() + "nitro,[N+](=O)[O-]\n")
    third = Runner(cfg, run_id="test-run-3").run()
    changed = {k for k in first["keys"] if first["keys"][k] != third["keys"][k]}
    assert changed == {"s7", "s8"}


def test_api(built):
    cfg_path, cfg, _ = built
    client = TestClient(create_app(cfg_path), base_url="http://127.0.0.1")
    assert client.get("/api/v1/health").json()["ok"]

    page = client.get("/api/v1/molecules", params={"limit": 3}).json()
    assert len(page["items"]) == 3 and page["next_after_id"] == page["items"][-1]["id"]
    nxt = client.get("/api/v1/molecules", params={"limit": 100, "after_id": page["next_after_id"]}).json()
    assert nxt["items"][0]["id"] > page["items"][-1]["id"]

    both = client.get("/api/v1/molecules", params={"vendors": "VendA,VendB", "vendor_mode": "all"}).json()["items"]
    assert {m["smiles"] for m in both} >= {"CCN(CC)CCOC(=O)c1ccc(N)cc1"}
    only_c = client.get("/api/v1/molecules", params={"vendors": "VendC", "vendor_mode": "only"}).json()["items"]
    assert all(m["vendors"] == ["VendC"] for m in only_c)
    clean = client.get("/api/v1/molecules", params={"exclude": "epoxide,maleimide,Br_count"}).json()["items"]
    assert all(not m["flags"]["epoxide"] and m["halogens"]["Br_count"] == 0 for m in clean)
    assert client.get("/api/v1/molecules", params={"exclude": "x; DROP TABLE molecules"}).status_code == 400
    assert client.get("/api/v1/molecules", params={"vendors": "Nobody"}).status_code == 400

    hit = client.get("/api/v1/molecules/lookup", params={"smiles": "CCN(CC)CCOC(=O)c1ccc(N)cc1.Cl"}).json()
    assert hit["match"] == "molecule" and hit["molecule"]["vendors"] == ["VendA", "VendB"]
    mol = client.get(f"/api/v1/molecules/{hit['molecule']['id']}").json()
    cl = client.get(f"/api/v1/clusters/{mol['cluster_id']}").json()
    assert any(m["id"] == mol["id"] for m in cl["members"])
    assert client.get("/api/v1/molecules/999999").status_code == 404

    assert client.get("/api/v1/stats").json()["counts"]["final_molecules"] == len(
        client.get("/api/v1/molecules", params={"limit": 1000}).json()["items"])
    names = {f["name"] for f in client.get("/api/v1/filters").json()}
    assert {"pains", "epoxide", "vinyl_ketone", "F_count"} <= names

    vendors = client.get("/api/v1/vendors").json()
    assert [v["name"] for v in vendors] == ["VendA", "VendB", "VendC"]
    assert vendors[0]["last_build"]["n_records"] == 4
    prev = client.post("/api/v1/vendors/VendB/preview", params={"n": 5}).json()
    assert {"smiles": "CCN(CC)CCOC(=O)c1ccc(N)cc1", "locator": None, "input": None, "reject": None} in prev

    bad = dict(vendors[2], files=["../../etc/passwd"])
    assert client.put("/api/v1/vendors/VendC", json=bad).status_code == 400
    new = {"name": "VendD", "format": "table", "files": ["c.smi"], "header": False, "smiles_column": 0}
    assert client.post("/api/v1/vendors", json=new).status_code == 201
    assert client.post("/api/v1/vendors", json=new).status_code == 409
    assert "VendD" in [v.name for v in load_config(cfg_path).vendors]
    assert client.delete("/api/v1/vendors/VendD").status_code == 204

    runs = client.get("/api/v1/runs").json()
    assert runs[0]["run_id"] == "test-run" and runs[0]["status"] == "done"
    assert {s["stage"] for s in runs[0]["stages"]} >= {"s1:VendA", "s4", "s8"}


def _wait(client, run_id, statuses, timeout=180):
    import time
    t = time.monotonic()
    while time.monotonic() - t < timeout:
        run = client.get(f"/api/v1/runs/{run_id}").json()
        if run["status"] in statuses:
            return run
        time.sleep(0.5)
    raise AssertionError(f"run {run_id} stuck in {run['status']}")


def test_api_run_lifecycle(mini_project):
    client = TestClient(create_app(mini_project), base_url="http://127.0.0.1")
    run = client.post("/api/v1/runs", json={"until": "s3"}).json()
    assert run["status"] == "queued"
    assert client.post("/api/v1/runs", json={}).status_code == 409   # one run at a time
    done = _wait(client, run["run_id"], {"done", "failed"})
    assert done["status"] == "done", client.get(f"/api/v1/runs/{run['run_id']}/log").text
    assert {s["stage"] for s in done["stages"]} == {"s1:VendA", "s1:VendB", "s1:VendC", "s2", "s3"}
    assert "stage s3" in client.get(f"/api/v1/runs/{run['run_id']}/log").text

    run = client.post("/api/v1/runs", json={"force": ["all"]}).json()
    _wait(client, run["run_id"], {"running", "done", "failed"})
    client.post(f"/api/v1/runs/{run['run_id']}/cancel")
    final = _wait(client, run["run_id"], {"cancelled", "done", "failed"})
    assert final["status"] in ("cancelled", "done")
    assert client.post("/api/v1/runs/nope/cancel").status_code == 404


@pytest.fixture
def homolog_project(mini_project):
    """mini_project plus a vendor whose molecules share fingerprints without being one compound."""
    import yaml
    cfg = yaml.safe_load(mini_project.read_text())
    data = cfg["data_root"]
    with open(f"{data}/d.smi", "w") as fh:
        fh.write("C1CCCC1\tD1\nC1CCCCC1\tD2\nNC(N)=O\tD3\n[15NH2][13C]([15NH2])=O\tD4\n"
                 "C[C@H](N)C(=O)O\tD5\nC[C@@H](N)C(=O)O\tD6\n")
    cfg["vendors"].append({"name": "VendD", "format": "table", "files": ["d.smi"],
                           "header": False, "smiles_column": 0})
    mini_project.write_text(yaml.safe_dump(cfg, sort_keys=False))
    return mini_project


def test_step6_merges_stereo_and_isotopes_not_homologs(homolog_project):
    cfg = load_config(homolog_project)
    result = Runner(cfg, run_id="homolog-run").run()
    db = sqlite3.connect(result["output_db"])
    db.row_factory = sqlite3.Row
    rows = {r["smiles"]: dict(r) for r in db.execute("SELECT * FROM molecules")}
    members = {r["smiles"]: dict(r) for r in db.execute("SELECT * FROM merged_members")}

    # cyclopentane / cyclohexane: identical fingerprints, same cluster, both kept
    assert "C1CCCC1" in rows and "C1CCCCC1" in rows
    assert rows["C1CCCC1"]["cluster_id"] == rows["C1CCCCC1"]["cluster_id"]
    assert rows["C1CCCC1"]["n_merged"] == rows["C1CCCCC1"]["n_merged"] == 0
    # labelled urea merges into urea (the unlabelled form is the representative)
    assert rows["NC(N)=O"]["n_merged"] == 1
    assert members["[15NH2][13C]([15NH2])=O"]["mol_id"] == rows["NC(N)=O"]["id"]
    # alanine enantiomers merge
    alanine = [r for s, r in rows.items() if s in ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O")]
    assert len(alanine) == 1 and alanine[0]["n_merged"] == 1

    collapse = __import__("json").loads(
        db.execute("SELECT value FROM stats WHERE key = 'collapse'").fetchone()[0])
    assert collapse["n_groups_with_isotopes"] == 1
    assert collapse["n_kept_separate"] >= 1
    assert ["C1CCCC1", "C1CCCCC1"] in collapse["examples_kept_separate"]
    centroids = db.execute("SELECT COUNT(*) FROM molecules WHERE is_centroid = 1").fetchone()[0]
    assert centroids == db.execute("SELECT COUNT(*) FROM clusters").fetchone()[0]

    report = verify(cfg, n_check=20)
    assert report["ok"], report
