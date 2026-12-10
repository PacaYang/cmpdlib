import gzip
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

FILTER_CSV = """Structure,SMARTS
steroid,[*]4~[*]~[*]~[*]3~[*]2~[*]~[*]~[*]1~[*]~[*]~[*]~[*]1~[*]2~[*]~[*]~[*]3~[*]4
epoxide,[OX2r3]1CC1
maleimide,O=C1C=CC(=O)N1
vinyl ketone,[CX3;!a]=[CX3;!a]-[C](=[O])-[#6]
"""


def cuda_available() -> bool:
    try:
        import torch
        return torch.cuda.is_available()
    except Exception:
        return False


needs_cuda = pytest.mark.skipif(not cuda_available(), reason="CUDA GPU required")


def mol_sdf(smiles_list, crlf=False, final_delim=True, props=True) -> str:
    from rdkit import Chem
    from rdkit.Chem import AllChem
    blocks = []
    for k, smi in enumerate(smiles_list):
        m = Chem.MolFromSmiles(smi)
        AllChem.Compute2DCoords(m)
        b = Chem.MolToMolBlock(m)
        if props:
            b += f">  <Catalog_ID>\nZ{k}\n\n>  <note>\nhas a $$$$ inside a value\n\n"
        blocks.append(b)
    text = "$$$$\n".join(blocks) + ("$$$$\n" if final_delim else "")
    return text.replace("\n", "\r\n") if crlf else text


@pytest.fixture
def mini_project(tmp_path):
    """Three tiny vendors exercising salts, stereo, cross-vendor duplicates, and bad records."""
    data = tmp_path / "data"
    data.mkdir()
    # Vendor A (SDF): free base, a stereoisomer, an epoxide, a maleimide
    (data / "a.sdf").write_text(mol_sdf([
        "CCN(CC)CCOC(=O)c1ccc(N)cc1",          # procaine free base
        "C[C@H](N)C(=O)Oc1ccccc1",             # (S) ester
        "C1OC1c1ccccc1",                       # epoxide
        "O=C1C=CC(=O)N1c1ccccc1",              # maleimide
    ], crlf=True))
    # Vendor B (TSV with header, gzipped): HCl salt of A's free base, the (R) stereoisomer, bad SMILES
    with gzip.open(data / "b.txt.gz", "wt") as fh:
        fh.write("SMILES\tID\n")
        fh.write("CCN(CC)CCOC(=O)c1ccc(N)cc1.Cl\tB1\n")
        fh.write("C[C@@H](N)C(=O)Oc1ccccc1\tB2\n")
        fh.write("not_a_smiles\tB3\n")
        fh.write("[Na+].[Cl-]\tB4\n")
        fh.write("CC(=O)Oc1ccccc1C(=O)O\tB5\n")
    # Vendor C (SMI, no header): sodium salt of aspirin (merges with B5 after uncharging), halogens
    (data / "c.smi").write_text(
        "CC(=O)Oc1ccccc1C(=O)[O-].[Na+]\tC1\n"
        "Clc1ccc(Br)cc1F\tC2\n"
        "\n"
        "CC(=O)C=C\tC3\n")
    (data / "filter.csv").write_text(FILTER_CSV)
    cfg_path = tmp_path / "vendors.yaml"
    cfg_path.write_text(f"""
data_root: {data}
work_dir: {tmp_path / 'work'}
output_dir: {tmp_path / 'output'}
filters_csv: filter.csv
vendors:
  - {{name: VendA, format: sdf, files: [a.sdf]}}
  - {{name: VendB, format: table, files: ["b.txt.gz"], header: true, smiles_column: SMILES}}
  - {{name: VendC, format: table, files: [c.smi], header: false, smiles_column: 0}}
pipeline: {{workers: 2, row_block: 8, col_block: 16}}
api: {{cors_origins: []}}
""")
    return cfg_path


# ---- a small published library, built directly (no GPU pipeline) -------------------------

CORES = ["c1ccccc1", "c1ccncc1", "C1CCNCC1", "c1ccc2[nH]ccc2c1", "C1CCOC1", "c1cnc2ccccc2n1", "O=C1CCCN1"]
SUBS = ["C", "CC", "O", "N", "Cl", "Br", "F", "I", "OC", "C(=O)O", "C(=O)N", "C#N", "[N+](=O)([O-])",
        "C1OC1", "S(=O)(=O)N", "C(F)(F)F", "CC(=O)", "C=CC(=O)", "OC(=O)C=C", ""]
EXTRA = ["S=C1SC(=Cc2ccccc2)C(=O)N1", "Oc1ccccc1O", "O=C1C=CC(=O)N1c1ccccc1",
         "C[C@]12CC[C@H]3[C@@H](CC=C4C[C@@H](O)CC[C@@]43C)[C@@H]1CC[C@@H]2O"]


def tiny_smiles(n_every: int = 9) -> list[str]:
    from rdkit import Chem, RDLogger
    RDLogger.DisableLog("rdApp.*")  # many generated combinations are invalid on purpose
    seen = set()
    for core in CORES:
        for a in SUBS:
            for b in SUBS:
                mol = Chem.MolFromSmiles(f"{a}{core}{b}")
                if mol is not None:
                    seen.add(Chem.MolToSmiles(mol))
    picked = sorted(seen)[::n_every]
    return sorted(set(picked) | {Chem.MolToSmiles(Chem.MolFromSmiles(s)) for s in EXTRA})


def write_library(path: Path, smiles: list[str], filters_csv: Path, vendors=("VendA", "VendB", "VendC"),
                  run_id: str = "tiny-build") -> None:
    """A library DB with the real schema and real properties; clusters are groups of 3."""
    import json
    import sqlite3

    from rdkit import Chem

    from vendorlib.chem import HALOGENS, Featurizer, load_custom_filters
    from vendorlib.db import INDEXES, create_schema

    custom = load_custom_filters(filters_csv)
    feat = Featurizer(custom)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    cols = create_schema(conn, Featurizer.columns(custom))
    rows = []
    for k, smi in enumerate(smiles):
        mask = k % 7 + 1
        names = "|".join(v for b, v in enumerate(vendors) if mask >> b & 1)
        merged = "CCO" if k == 0 else None
        rows.append((k + 1, smi, names, mask, bin(mask).count("1"), k // 3, int(k % 3 == 0),
                     int(merged is not None), merged, *feat.featurize(Chem.MolFromSmiles(smi))))
    conn.executemany(f"INSERT INTO molecules ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})", rows)
    conn.execute("INSERT INTO merged_members VALUES ('CCO', 1, 'VendA', 1)")
    n_clusters = (len(smiles) + 2) // 3
    conn.executemany("INSERT INTO clusters VALUES (?,?,?,?)",
                     [(c, 3 * c + 1, min(3, len(smiles) - 3 * c), min(3, len(smiles) - 3 * c))
                      for c in range(n_clusters)])
    flag_rows = [("pains", "pains", "PAINS")] + [(n, "halogen", f"Z={z}") for n, z in HALOGENS]
    flag_rows += [(n, "smarts", s) for n, s in custom]
    idx = {c: i for i, c in enumerate(cols)}
    conn.executemany("INSERT INTO filter_defs VALUES (?,?,?,?)",
                     [(n, kind, d, sum(1 for r in rows if r[idx[n]])) for n, kind, d in flag_rows])
    conn.executemany("INSERT INTO vendors VALUES (?,?,?,?,?,?,?,?)",
                     [(b + 1, b, v, "[]", 10, 10, 10, 10) for b, v in enumerate(vendors)])
    conn.executemany("INSERT INTO build_info VALUES (?,?)",
                     [("run_id", run_id), ("stage_keys", json.dumps({}))])
    conn.execute("INSERT INTO stats VALUES (?,?)", ("counts", json.dumps(
        {"final_molecules": len(rows), "clusters": n_clusters})))
    conn.executescript(INDEXES)
    conn.execute("ANALYZE")
    conn.commit()
    conn.close()


@pytest.fixture
def tiny_library(mini_project):
    """mini_project plus a published full and subset library (same content); returns
    (cfg_path, db_path, smiles)."""
    import os

    from vendorlib.config import load_config
    cfg = load_config(mini_project)
    smiles = tiny_smiles()
    db = mini_project.parent / "builds" / "tiny" / "library.db"
    write_library(db, smiles, cfg.path(cfg.filters_csv))
    for sub in ("", "subset"):
        link = cfg.output / sub / "library.db"
        link.parent.mkdir(parents=True, exist_ok=True)
        os.symlink(db, link)
    return mini_project, db, smiles


def wait_for(fn, done, timeout=120, interval=0.2):
    """Poll fn() until done(result) is true; returns the last result."""
    import time
    t = time.monotonic()
    while True:
        out = fn()
        if done(out):
            return out
        if time.monotonic() - t > timeout:
            raise AssertionError(f"timed out waiting; last state: {out}")
        time.sleep(interval)
