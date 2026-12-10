"""Upload format detection and conversion: the canonical file must feed S1 exactly like the raw input."""

import gzip
import io
import zipfile

import pytest
from rdkit import Chem
from rdkit.Chem import AllChem

from conftest import mol_sdf
from vendorlib.chem import StandardizeError, Standardizer
from vendorlib.config import VendorSpec
from vendorlib.formats import FormatError, convert, detect, expand_zip, review, safe_filename
from vendorlib.readers import iter_sdf_tasks, iter_table_tasks, parse_sdf_block, parse_table_chunk

SMILES = ["CCN(CC)CCOC(=O)c1ccc(N)cc1", "C[C@H](N)C(=O)Oc1ccccc1", "C1OC1c1ccccc1",
          "O=C1C=CC(=O)N1c1ccccc1", "CC(=O)Oc1ccccc1C(=O)O", "Clc1ccc(Br)cc1F",
          "CCN(CC)CCOC(=O)c1ccc(N)cc1.Cl", "c1ccc2[nH]ccc2c1", "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
          "OC(=O)CCc1ccccc1", "N#Cc1ccncc1", "COc1ccc(CCN)cc1"]
CANON = VendorSpec(name="C", format="table", files=["x"], delimiter="\t", header=True, smiles_column="smiles")
SDF = VendorSpec(name="C", format="sdf", files=["x"])
STD = Standardizer()


def s1(path, spec):
    """What S1 ingest would produce: standardized SMILES and reject reasons, in order."""
    smiles, rejects = [], []
    if spec.format == "sdf":
        for task, _ in iter_sdf_tasks(path, 1 << 16):
            r = parse_sdf_block(task)
            smiles += r.smiles
            rejects += [x[2] for x in r.rejects]
    else:
        for task, _ in iter_table_tasks(path, spec, 7):
            r = parse_table_chunk(task)
            smiles += r.smiles
            rejects += [x[2] for x in r.rejects]
    return smiles, rejects


def expected(cells):
    smiles, rejects = [], []
    for c in cells:
        if not c:
            rejects.append("missing_smiles")
            continue
        try:
            smiles.append(STD.from_smiles(c)[0])
        except StandardizeError as e:
            rejects.append(e.reason)
    return smiles, rejects


def roundtrip(tmp_path, name, data, overrides=None):
    raw = tmp_path / name
    raw.write_bytes(data) if isinstance(data, bytes) else raw.write_text(data)
    det = detect(raw, overrides)
    out = tmp_path / "canonical"
    out.mkdir(exist_ok=True)
    conv = convert(raw, det, out, 1)
    return det, conv, out / conv["canonical"]


# ---- tables -----------------------------------------------------------------

@pytest.mark.parametrize("name, text, delim, header, col", [
    ("a.smi", "".join(f"{s} ID{k}\n" for k, s in enumerate(SMILES)), "whitespace", False, 0),
    ("a.smi", "".join(f"{s}\tID{k}\n" for k, s in enumerate(SMILES)), "tab", False, 0),
    ("a.txt", "SMILES\tSMILES_CANONICAL\tID\n" + "".join(f"{s}\t{s}\tM{k}\n" for k, s in enumerate(SMILES)),
     "tab", True, 0),
    ("ids_first.tsv", "".join(f"MCULE-{k}\t{s}\n" for k, s in enumerate(SMILES)), "tab", False, 1),
    ("a.csv", "id,name,smiles\n" + "".join(f'{k},"Name, with comma {k}",{s}\n' for k, s in enumerate(SMILES)),
     "comma", True, 2),
    ("bom.csv", "\ufeffSMILES,ID\n" + "".join(f"{s},{k}\n" for k, s in enumerate(SMILES)), "comma", True, 0),
    ("eu.csv", "Catalog;Price;Smiles\n" + "".join(f"X{k};1,5;{s}\n" for k, s in enumerate(SMILES)),
     "semicolon", True, 2),
    ("noheader_badfirst.smi", "not_a_smiles X\n" + "".join(f"{s} Z{k}\n" for k, s in enumerate(SMILES)),
     "whitespace", True, 0),  # ambiguous: an unparseable first row is read as a header
])
def test_table_detection_and_roundtrip(tmp_path, name, text, delim, header, col):
    det, conv, canon = roundtrip(tmp_path, name, text.encode("utf-8"))
    assert det["format"] == "table"
    assert (det["delimiter"], det["header"], det["smiles_column"]) == (delim, header, col)
    rows = [line for line in text.lstrip("\ufeff").splitlines() if line.strip()]
    assert conv["n_records"] == len(rows) - header
    assert s1(canon, CANON) == expected(SMILES)


def test_cxsmiles_kept_with_its_smiles(tmp_path):
    lines = [f"{s} |r| CX{k}" if k % 2 else f"{s} CX{k}" for k, s in enumerate(SMILES)]
    det, _, canon = roundtrip(tmp_path, "a.cxsmiles", "\n".join(lines) + "\n")
    assert det["delimiter"] == "whitespace" and det["smiles_column"] == 0
    with gzip.open(canon, "rt") as fh:
        cells = [line.split("\t")[0] for line in fh.read().splitlines()[1:]]
    assert cells[1] == SMILES[1] + " |r|"
    assert s1(canon, CANON)[0] == expected(SMILES)[0]


def test_gzip_detected_by_content_and_crlf(tmp_path):
    text = "SMILES\tID\r\n" + "".join(f"{s}\tB{k}\r\n" for k, s in enumerate(SMILES))
    det, _, canon = roundtrip(tmp_path, "download", gzip.compress(text.encode()))
    assert det["container"] == "gzip" and det["header"] and det["smiles_column"] == 0
    assert s1(canon, CANON) == expected(SMILES)


def test_empty_and_bad_cells_reach_s1_as_rejects(tmp_path):
    cells = SMILES[:6] + ["", "not_a_smiles", "[Na+].[Cl-]"] + SMILES[6:]
    text = "smiles,id\n" + "".join(f"{c},{k}\n" for k, c in enumerate(cells))
    det, conv, canon = roundtrip(tmp_path, "x.csv", text)
    assert conv["n_empty_smiles"] == 1 and conv["n_records"] == len(cells)
    got = s1(canon, CANON)
    assert got == expected(cells)
    assert sorted(got[1]) == ["inorganic", "missing_smiles", "parse_error"]


def test_overrides(tmp_path):
    text = "a\tb\n" + "".join(f"{s}\t{SMILES[-1 - k]}\n" for k, s in enumerate(SMILES))
    det, _, canon = roundtrip(tmp_path, "two.tsv", text, {"smiles_column": 1, "header": True})
    assert det["smiles_column"] == 1
    assert s1(canon, CANON)[0] == expected(SMILES[::-1])[0]
    det, _, _ = roundtrip(tmp_path, "two.tsv", text, {"smiles_column": "b"})
    assert det["smiles_column"] == 1
    with pytest.raises(FormatError, match="not in the header"):
        detect(tmp_path / "two.tsv", {"smiles_column": "nope", "header": True})
    with pytest.raises(FormatError, match="unknown override"):
        detect(tmp_path / "two.tsv", {"bogus": 1})


# ---- SDF ----------------------------------------------------------------------

@pytest.mark.parametrize("crlf, final", [(False, True), (True, True), (False, False)])
def test_sdf_variants(tmp_path, crlf, final):
    text = mol_sdf(SMILES, crlf=crlf, final_delim=final)
    det, conv, canon = roundtrip(tmp_path, "lib.sdf", text.encode())
    assert det["format"] == "sdf" and conv["n_records"] == len(SMILES)
    assert s1(canon, SDF)[0] == expected(SMILES)[0]


def test_sdf_gzip_without_suffix_and_v3000(tmp_path):
    blocks = []
    for s in SMILES:
        m = Chem.MolFromSmiles(s)
        AllChem.Compute2DCoords(m)
        blocks.append(Chem.MolToV3KMolBlock(m))
    data = gzip.compress(("$$$$\n".join(blocks) + "$$$$\n").encode())
    det, conv, canon = roundtrip(tmp_path, "export_42", data)
    assert det["container"] == "gzip" and det["format"] == "sdf"
    assert canon.name.endswith(".sdf.gz")  # S1 chooses gzip by suffix
    assert s1(canon, SDF)[0] == expected(SMILES)[0]


def test_truncated_gzip(tmp_path):
    block = mol_sdf(SMILES)
    data = gzip.compress((block * 400).encode())  # ~3 MB: the cut lies beyond detect's 1 MB sample
    raw = tmp_path / "cut.sdf.gz"
    raw.write_bytes(data[: len(data) // 2])
    det = detect(raw)
    with pytest.raises(FormatError, match="truncated"):
        convert(raw, det, tmp_path, 1)
    assert not list(tmp_path.glob("cut.v1*"))
    small = tmp_path / "small.sdf.gz"   # cut inside the sample: rejected by detect
    small.write_bytes(gzip.compress(block.encode())[:300])
    with pytest.raises(FormatError, match="damaged gzip"):
        detect(small)
    table = tmp_path / "cut.smi.gz"     # tables fail in convert the same way
    text = "".join(f"{s} ID{k}\n" for k, s in enumerate(SMILES * 30000))  # unique IDs: compresses poorly
    packed = gzip.compress(text.encode())
    assert len(text) > 2 * (1 << 20)
    table.write_bytes(packed[: len(packed) // 2])
    with pytest.raises(FormatError, match="cannot read"):
        convert(table, detect(table), tmp_path, 1)


# ---- XLSX ---------------------------------------------------------------------

def _xlsx(path, sheets):
    import openpyxl
    wb = openpyxl.Workbook()
    wb.remove(wb.active)
    for name, rows in sheets.items():
        ws = wb.create_sheet(name)
        for r in rows:
            ws.append(r)
    wb.save(path)


def test_xlsx_second_sheet_column_c(tmp_path):
    raw = tmp_path / "order.xlsx"
    _xlsx(raw, {"Notes": [["prepared by", "x"], ["date", 2026]],
                "Compounds": [["ID", "Price", "Structure"]]
                + [[f"C{k}", 10.5 + k, s] for k, s in enumerate(SMILES)]
                + [["C99", 1.0, None]]})
    det = detect(raw)
    assert (det["container"], det["sheet"], det["header"], det["smiles_column"]) == ("xlsx", "Compounds", True, 2)
    conv = convert(raw, det, tmp_path, 1)
    assert conv["n_records"] == len(SMILES) + 1 and conv["n_empty_smiles"] == 1
    smiles, rejects = s1(tmp_path / conv["canonical"], CANON)
    assert smiles == expected(SMILES)[0] and rejects == ["missing_smiles"]
    with gzip.open(tmp_path / conv["canonical"], "rt") as fh:
        assert fh.read().splitlines()[1].endswith("\tCompounds!2")


def test_xlsx_no_smiles(tmp_path):
    raw = tmp_path / "prices.xlsx"
    _xlsx(raw, {"S": [["a", "b"], [1, 2], [3, 4]]})
    with pytest.raises(FormatError, match="no sheet has a SMILES column"):
        detect(raw)


# ---- containers and errors ----------------------------------------------------

def test_zip_members_and_zip_slip(tmp_path):
    raw = tmp_path / "bundle.zip"
    with zipfile.ZipFile(raw, "w") as z:
        z.writestr("../../evil/a.smi", "".join(f"{s} A{k}\n" for k, s in enumerate(SMILES)))
        z.writestr("dir/b.sdf", mol_sdf(SMILES[:3]))
        z.writestr("__MACOSX/._b.sdf", "junk")
    assert detect.__module__  # zip itself is expanded by the upload job, not detected
    dest = tmp_path / "raw"
    dest.mkdir()
    files = expand_zip(raw, dest, 10 ** 9, set())
    assert sorted(f.name for f in files) == ["a.smi", "b.sdf"]
    assert all(f.parent == dest for f in files)
    assert detect(dest / "a.smi")["format"] == "table" and detect(dest / "b.sdf")["format"] == "sdf"
    with pytest.raises(FormatError, match="upload limit"):
        expand_zip(raw, tmp_path, 100, set())


@pytest.mark.parametrize("data, msg", [
    (b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1" + b"\0" * 600, "legacy Excel"),
    (b"BZh91AY&SY" + b"\0" * 100, "bzip2"),
    (bytes(range(256)) * 8, "binary"),
    (b"", "empty"),
    (b"hello world\nthis is not chemistry\nat all\n", "no SMILES column"),
    (b"@<TRIPOS>MOLECULE\nx\n", "MOL2"),
])
def test_rejected_inputs(tmp_path, data, msg):
    raw = tmp_path / "f.dat"
    raw.write_bytes(data)
    with pytest.raises(FormatError, match=msg):
        detect(raw)


def test_tar_gz_rejected(tmp_path):
    import tarfile
    raw = tmp_path / "a.tar.gz"
    with tarfile.open(raw, "w:gz") as t:
        info = tarfile.TarInfo("a.smi")
        body = b"CCO x\n"
        info.size = len(body)
        t.addfile(info, io.BytesIO(body))
    with pytest.raises(FormatError, match="tar"):
        detect(raw)


def test_safe_filename():
    assert safe_filename("../../etc/passwd") == "passwd"
    assert safe_filename("C:\\Users\\x\\My File (1).sdf") == "My_File_1_.sdf"
    assert safe_filename(".hidden") == "hidden"
    assert safe_filename("") == "file"


def test_review_sample(tmp_path):
    cells = SMILES + ["CCN(CC)CCOC(=O)c1ccc(N)cc1.Cl", "not_a_smiles"]
    _, _, canon = roundtrip(tmp_path, "r.smi", "".join(f"{c} X\n" for c in cells))
    rev = review(canon, "table", STD)
    assert rev["n"] == len(cells) and rev["rejected"] == 1
    assert rev["clean_actions"]["desalted"] == 2
    assert rev["reject_examples"][0]["reject"] == "parse_error"
    _, _, canon = roundtrip(tmp_path, "bad.smi", "".join("xx%d CCO\n" % k for k in range(10)),
                            {"smiles_column": 0})
    assert review(canon, "table", STD)["warnings"]


def test_failed_detection_reports_columns(tmp_path):
    raw = tmp_path / "codes.csv"
    raw.write_text("code,price\n" + "".join(f"X{k},{k}.5\n" for k in range(20)))
    with pytest.raises(FormatError) as e:
        detect(raw)
    det = e.value.detection  # nothing parses, so row 1 can't be told apart from a header: it stays in the sample
    assert det["delimiter"] == "comma" and det["n_columns"] == 2
    assert det["sample"][0] == ["code", "price"] and det["sample"][1] == ["X0", "0.5"]
