"""The built web UI in a real browser, on a small published library (no GPU needed).

Skips when the frontend is not built (cd frontend && npm run build) or Chromium for
Playwright is not installed.
"""

import socket
import sqlite3
import threading
import time

import pytest
from rdkit import Chem

from conftest import ROOT
from vendorlib.config import load_config

sync_api = pytest.importorskip("playwright.sync_api")
DIST = ROOT / "frontend" / "dist"


@pytest.fixture
def server(tiny_library):
    if not (DIST / "index.html").exists():
        pytest.skip("frontend not built (cd frontend && npm run build)")
    import uvicorn

    from vendorlib.api.app import create_app
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    srv = uvicorn.Server(uvicorn.Config(create_app(tiny_library[0], ui_dir=DIST), host="127.0.0.1",
                                        port=port, log_level="warning"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    while not srv.started:
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}", tiny_library
    srv.should_exit = True
    t.join(10)


@pytest.fixture
def browser_page(server):
    with sync_api.sync_playwright() as p:
        try:
            browser = p.chromium.launch()
        except Exception as e:  # browser binaries missing
            pytest.skip(f"Chromium for Playwright is not available: {e}")
        page = browser.new_page(viewport={"width": 1360, "height": 1000}, accept_downloads=True)
        page.errors = []
        page.on("pageerror", lambda e: page.errors.append(str(e)))
        yield page, *server
        browser.close()


def _count_text(page) -> str:
    return page.locator("h1.count .count-n").inner_text(timeout=30000)


def test_browse_filter_scan_download(browser_page, tmp_path):
    page, base, (cfg_path, db, smiles) = browser_page
    page.goto(base + "/", wait_until="networkidle")
    assert _count_text(page) == f"{len(smiles):,}"
    assert page.locator(".sheet .mol").count() > 0

    page.get_by_label("MW from").fill("150")
    page.locator(".range-input").nth(1).locator("input").fill("300")
    page.locator(".flag-row", has_text="PAINS").get_by_role("radio", name="Exclude").click()
    expect = page.request.get(f"{base}/api/v1/molecules/count?mw_min=150&mw_max=300&exclude=pains").json()["n"]
    sync_api.expect(page.locator("h1.count .count-n")).to_have_text(f"{expect:,}", timeout=30000)

    page.get_by_role("button", name="Add a SMARTS pattern").click()
    page.get_by_label("SMARTS pattern").fill("c1ccccc1")
    page.get_by_role("radio", name="Keep only matches").click()
    page.get_by_role("button", name="Run the substructure search").click()
    sync_api.expect(page.locator(".scan")).to_contain_text("patterns are applied", timeout=120000)
    conn = sqlite3.connect(db)
    rows = conn.execute("SELECT smiles FROM molecules WHERE mw >= 150 AND mw <= 300 AND pains = 0").fetchall()
    conn.close()
    benzene = Chem.MolFromSmarts("c1ccccc1")
    n_hit = sum(Chem.MolFromSmiles(s).HasSubstructMatch(benzene) for (s,) in rows)
    sync_api.expect(page.locator("h1.count .count-n")).to_have_text(f"{n_hit:,}")

    with page.expect_download() as dl:
        page.get_by_role("link", name=f"Download all {n_hit:,} as CSV").click()
    path = tmp_path / dl.value.suggested_filename
    dl.value.save_as(path)
    assert path.read_text().count("\n") == n_hit + 1

    page.locator(".mol-hit").first.click()
    sync_api.expect(page.locator("dialog.drawer .facts")).to_be_visible()
    page.keyboard.press("Escape")
    sync_api.expect(page.locator("dialog.drawer")).to_have_count(0)
    assert page.errors == []


ACYCLIC = ["CCCCCCO", "CC(=O)OCC", "NCCCCN", "CCOC(=O)C=C", "CC(C)CC(=O)O"]


def test_ring_filter(browser_page, tmp_path):
    from conftest import write_library
    page, base, (cfg_path, db, smiles) = browser_page
    fcsv = tmp_path / "filter.csv"  # the project's filter.csv row: ring,[R]
    fcsv.write_text("Structure,SMARTS\nepoxide,[OX2r3]1CC1\nring,[R]\n")
    db.unlink()  # the server opens the library on first request, so it can still be replaced
    lib_smiles = sorted(set(smiles) | {Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in ACYCLIC})
    write_library(db, lib_smiles, fcsv)
    n_acyclic = len(ACYCLIC)

    page.goto(base + "/", wait_until="networkidle")
    rings = page.locator("section", has=page.locator("#h-rings"))
    sync_api.expect(rings).to_contain_text(f"{len(lib_smiles) - n_acyclic:,} molecules in the library have a ring")
    assert page.locator(".flag-row", has_text="Ring").count() == 0  # not listed as an unwanted structure

    rings.get_by_role("radio", name="No rings").click()
    sync_api.expect(page.locator("h1.count .count-n")).to_have_text(f"{n_acyclic:,}", timeout=30000)
    with page.expect_download() as dl:
        page.get_by_role("link", name=f"Download all {n_acyclic:,} as CSV").click()
    path = tmp_path / "acyclic.csv"
    dl.value.save_as(path)
    import csv as csvmod
    rows = list(csvmod.DictReader(path.open()))
    assert sorted(r["smiles"] for r in rows) == sorted(Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in ACYCLIC)
    assert all(r["ring"] == "0" for r in rows)

    rings.get_by_role("radio", name="At least one ring").click()
    sync_api.expect(page.locator("h1.count .count-n")).to_have_text(f"{len(lib_smiles) - n_acyclic:,}", timeout=30000)
    assert page.locator(".badge", has_text="Ring").count() == 0  # nearly everything has a ring: no badge
    rings.get_by_role("radio", name="Any").click()
    sync_api.expect(page.locator("h1.count .count-n")).to_have_text(f"{len(lib_smiles):,}", timeout=30000)
    assert page.errors == []


def test_ring_filter_missing_in_old_build(browser_page):
    page, base, _ = browser_page  # tiny_library's filter.csv has no ring row, like builds before 2026-12-10
    page.goto(base + "/", wait_until="networkidle")
    sync_api.expect(page.locator("section", has=page.locator("#h-rings"))).to_contain_text("no ring flag")
    assert page.errors == []


def test_upload_review_apply(browser_page, tmp_path):
    page, base, (cfg_path, db, smiles) = browser_page
    csv = tmp_path / "order.csv"
    csv.write_text("Catalog,Name,SMILES\n" + "".join(f'N{k},"Name, {k}",{s}\n' for k, s in enumerate(smiles[:40])))
    page.goto(base + "/#update", wait_until="networkidle")
    page.get_by_label("Vendor", exact=True).select_option("__new__")
    page.get_by_label("New vendor name").fill("NovaChem")
    page.locator("input[type=file]").set_input_files(str(csv))
    page.get_by_role("button", name="Upload and check").click()
    card = page.locator("article.upload", has_text="NovaChem")
    sync_api.expect(card).to_contain_text("Ready to review", timeout=120000)
    sync_api.expect(card.locator(".sample-stats")).to_contain_text("Of the first 40 records, 40 (100%)")
    picked = card.get_by_label("SMILES column").evaluate("e => e.options[e.selectedIndex].text")
    assert picked.startswith("SMILES")
    card.get_by_role("button", name="Add NovaChem").click()
    sync_api.expect(card).to_contain_text("Applied")
    assert load_config(cfg_path).vendor("NovaChem").files[0].endswith("order.v1.tsv.gz")
    sync_api.expect(page.locator(".plan > p")).to_contain_text("NovaChem")
    assert page.errors == []
