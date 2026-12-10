import gzip

import pytest
from rdkit import Chem

from conftest import mol_sdf
from vendorlib.config import VendorSpec
from vendorlib.readers import (iter_sdf_tasks, iter_table_tasks, parse_sdf_block, parse_table_chunk,
                               table_column_index)

SMILES = ["CCO", "c1ccccc1O", "CC(=O)Oc1ccccc1C(=O)O.Cl", "C[C@H](N)C(=O)O", "CCN(CC)CC", "O=C1C=CC(=O)N1C"]


def _read_sdf(path, block, limit=None):
    smiles, n, rejects = [], 0, []
    for task, _ in iter_sdf_tasks(path, block, limit):
        r = parse_sdf_block(task)
        smiles += r.smiles
        n += r.n_records
        rejects += r.rejects
    return smiles, n, rejects


@pytest.mark.parametrize("crlf", [False, True])
@pytest.mark.parametrize("final_delim", [False, True])
@pytest.mark.parametrize("block", [7, 64, 333, 1 << 20])
def test_sdf_blocks_match_rdkit(tmp_path, crlf, final_delim, block):
    path = tmp_path / "x.sdf"
    path.write_bytes(mol_sdf(SMILES * 5, crlf=crlf, final_delim=final_delim).encode())
    ref = [Chem.MolToSmiles(m) for m in Chem.ForwardSDMolSupplier(str(path))]
    smiles, n, rejects = _read_sdf(path, block)
    assert n == len(SMILES) * 5 and not rejects
    # standardization changes the salt record, so compare record count and the untouched ones
    assert len(smiles) == len(ref)
    assert [s for s, r in zip(smiles, ref) if "." not in r] == [r for r in ref if "." not in r]


def test_sdf_gz_and_limit(tmp_path):
    path = tmp_path / "x.sdf.gz"
    with gzip.open(path, "wt") as fh:
        fh.write(mol_sdf(SMILES * 3))
    assert _read_sdf(path, 50)[1] == 18
    for limit in (1, 5, 17):
        assert _read_sdf(path, 50, limit)[1] == limit


def test_sdf_bad_record(tmp_path):
    path = tmp_path / "x.sdf"
    path.write_text(mol_sdf(["CCO"]) + "garbage\nno molblock here\n$$$$\n" + mol_sdf(["CCN"]))
    smiles, n, rejects = _read_sdf(path, 1 << 20)
    assert n == 3 and smiles == ["CCO", "CCN"]
    assert rejects[0][2] == "no_molblock" and rejects[0][0].startswith("byte:")


def test_table_header_and_columns(tmp_path):
    path = tmp_path / "t.txt.gz"
    with gzip.open(path, "wt") as fh:
        fh.write("SMILES\tSMILES_CANONICAL\tID\r\n")
        fh.write("C(C)O\tCCO\tM1\r\n\r\nxx\tCCO\tM2\r\nc1ccccc1O\tOc1ccccc1\tM3\r\n")
    spec = VendorSpec(name="M", format="table", files=["t.txt.gz"], header=True, smiles_column="SMILES")
    results = [parse_table_chunk(t) for t, _ in iter_table_tasks(path, spec, 2)]
    assert sum(r.n_records for r in results) == 3
    assert [s for r in results for s in r.smiles] == ["CCO", "Oc1ccccc1"]
    rejects = [x for r in results for x in r.rejects]
    assert rejects == [("line:4", "xx", "parse_error")]


def test_column_index_errors():
    with pytest.raises(ValueError):
        table_column_index(None, VendorSpec(name="X", format="table", files=["f"], smiles_column="SMILES"))
    with pytest.raises(ValueError):
        table_column_index("A\tB\n", VendorSpec(name="X", format="table", files=["f"], header=True,
                                                 smiles_column="SMILES"))
    assert table_column_index(None, VendorSpec(name="X", format="table", files=["f"], smiles_column="1")) == 1
