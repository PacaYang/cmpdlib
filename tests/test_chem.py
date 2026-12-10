import pytest
from rdkit import Chem
from rdkit.Chem import Crippen

from conftest import ROOT
from vendorlib.chem import (ACTION_DESALTED, ACTION_LARGEST_FRAGMENT, ACTION_NONE, Featurizer,
                            Fingerprinter, StandardizeError, Standardizer, load_custom_filters,
                            parent_key, unpack_fp)


@pytest.fixture(scope="module")
def std():
    return Standardizer()


@pytest.mark.parametrize("salt", [
    "CCN(CC)CCOC(=O)c1ccc(N)cc1.Cl",
    "CCN(CC)CCOC(=O)c1ccc(N)cc1.Br",
    "CCN(CC)CCOC(=O)c1ccc(N)cc1.OC(=O)C(F)(F)F",
    "CCN(CC)CCOC(=O)c1ccc(N)cc1.CS(=O)(=O)O",
    "CCN(CC)CCOC(=O)c1ccc(N)cc1.OC(=O)/C=C\\C(=O)O",
    "CCN(CC)CCOC(=O)c1ccc(N)cc1.O",
    "CC[NH+](CC)CCOC(=O)c1ccc(N)cc1.[Cl-]",
])
def test_desalting_gives_free_base(std, salt):
    parent, _ = std.from_smiles("CCN(CC)CCOC(=O)c1ccc(N)cc1")
    smi, action = std.from_smiles(salt)
    assert smi == parent
    assert action == ACTION_DESALTED


def test_sodium_carboxylate_neutralized(std):
    assert std.from_smiles("CC(=O)Oc1ccccc1C(=O)[O-].[Na+]") == (
        std.from_smiles("CC(=O)Oc1ccccc1C(=O)O")[0], ACTION_DESALTED)
    # covalent Na is disconnected by Cleanup, then removed as a salt
    assert std.from_smiles("CC(=O)O[Na]")[0] == "CC(=O)O"


def test_mixture_keeps_largest_fragment(std):
    smi, action = std.from_smiles("c1ccccc1O.CCCCCCCCN")
    assert smi == "CCCCCCCCN"
    assert action == ACTION_LARGEST_FRAGMENT


@pytest.mark.parametrize("smiles,reason", [
    ("[Na+].[Cl-]", "inorganic"), ("O", "inorganic"), ("not_a_smiles", "parse_error"),
])
def test_rejects(std, smiles, reason):
    with pytest.raises(StandardizeError) as e:
        std.from_smiles(smiles)
    assert e.value.reason == reason


def test_quaternary_and_stereo_kept(std):
    assert std.from_smiles("C[N+](C)(C)CCO") == ("C[N+](C)(C)CCO", ACTION_NONE)
    smi, _ = std.from_smiles("C[C@H](N)C(=O)O.Cl")
    assert "@" in smi


def test_mesoionic_roundtrip(std):
    # rdMolStandardize.Cleanup breaks this ring; the fallback must still give readable SMILES
    smi, _ = std.from_smiles("[N+]1(C2=CC=C(C=C2)Br)=NOC([O-])=N1")
    assert Chem.MolFromSmiles(smi) is not None


def test_custom_salts_file(tmp_path):
    salts = tmp_path / "salts.txt"
    salts.write_text("// extra counterions\nCC(C)(C)N\ttert-butylamine\n")
    smiles = "CC(=O)Oc1ccccc1C(=O)O.CC(C)(C)N"
    # without the extra salt the larger amine-free fragment is still chosen, but as a mixture
    assert Standardizer().from_smiles(smiles)[1] == ACTION_LARGEST_FRAGMENT
    assert Standardizer(salts).from_smiles(smiles) == ("CC(=O)Oc1ccccc1C(=O)O", ACTION_DESALTED)


@pytest.fixture(scope="module")
def featurizer():
    return Featurizer(load_custom_filters(ROOT / "filter.csv"))


def _feat(featurizer, smiles):
    custom = load_custom_filters(ROOT / "filter.csv")
    cols = [c for c, _ in Featurizer.columns(custom)]
    return dict(zip(cols, featurizer.featurize(Chem.MolFromSmiles(smiles))))


@pytest.mark.parametrize("flag,positive,negative", [
    ("steroid", "C[C@]12CC[C@H]3[C@@H](CC=C4C[C@@H](O)CC[C@@]43C)[C@@H]1CC[C@@H]2O", "c1ccc2ccccc2c1"),
    ("flavonoid", "O=c1cc(-c2ccccc2)oc2ccccc12", "O=C(C=Cc1ccccc1)c1ccccc1"),
    ("epoxide", "C1OC1c1ccccc1", "C1COC1c1ccccc1"),
    ("maleimide", "O=C1C=CC(=O)N1c1ccccc1", "O=C1CCC(=O)N1c1ccccc1"),
    ("acrylate", "C=CC(=O)OCC", "C=CC(=O)NCC"),
    ("vinyl_ketone", "CC(=O)C=C", "CC(=O)c1ccccc1"),
    ("vinyl_ketone", "COC=CC(C)=O", "CC(O)=CC(C)=O"),   # enol of a 1,3-dicarbonyl is not flagged
    ("ring", "c1ccccc1", "CCCCO"),
    ("pains", "O=C1C(=Cc2ccccc2)SC(=S)N1", "CC(=O)Oc1ccccc1C(=O)O"),
])
def test_flags(featurizer, flag, positive, negative):
    assert _feat(featurizer, positive)[flag] == 1
    assert _feat(featurizer, negative)[flag] == 0


def test_halogens_and_props(featurizer):
    f = _feat(featurizer, "Clc1ccc(Br)cc1F")
    assert (f["F_count"], f["Cl_count"], f["Br_count"], f["I_count"]) == (1, 1, 1, 0)
    assert f["mw"] == pytest.approx(209.445, abs=1e-3)  # C6H3BrClF, average MW (Descriptors.MolWt)
    assert f["logp"] == pytest.approx(Crippen.MolLogP(Chem.MolFromSmiles("Clc1ccc(Br)cc1F")))


def test_fingerprint_packing_matches_rdkit():
    fpr = Fingerprinter(2, 4096)
    mol = Chem.MolFromSmiles("CC(=O)Oc1ccccc1C(=O)O")
    bits = set(fpr.gen.GetFingerprint(mol).GetOnBits())
    assert set(unpack_fp(fpr.packed(mol), 4096).nonzero()[0].tolist()) == bits


@pytest.mark.parametrize("a,b,same", [
    ("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O", True),          # enantiomers
    ("C/C=C/C(=O)O", "C/C=C\\C(=O)O", True),               # E/Z
    ("NC(N)=O", "[15NH2][13C]([15NH2])=O", True),           # 13C/15N label
    ("CC(=O)O", "[2H]C([2H])([2H])C(=O)O", True),           # deuterium label
    ("C1CCCC1", "C1CCCCC1", False),                         # homologs share Morgan bits
    ("C1COCCO1", "C1COCCOCCOCCO1", False),
])
def test_parent_key(a, b, same):
    assert (parent_key(Chem.MolFromSmiles(a)) == parent_key(Chem.MolFromSmiles(b))) is same


def test_homologs_share_fingerprint():
    """Why step 6 needs parent_key: these differ but have identical Morgan bit fingerprints."""
    fpr = Fingerprinter(2, 4096)
    a, b = (fpr.packed(Chem.MolFromSmiles(s)) for s in ("C1CCCC1", "C1CCCCC1"))
    assert (a == b).all()
