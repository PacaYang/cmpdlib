"""GPU neighbour search vs brute force, and Butina vs rdkit.ML.Cluster.Butina."""

import itertools

import numpy as np
import pytest
from rdkit import Chem, DataStructs
from rdkit.Chem import rdEnumerateStereoisomers
from rdkit.ML.Cluster import Butina

from conftest import needs_cuda
from vendorlib.chem import Fingerprinter
from vendorlib.stages.s4_neighbors import load_pairs, search_pairs
from vendorlib.stages.s5_butina import build_csr, butina

BASE = ["CCN(CC)CCOC(=O)c1ccc(N)cc1", "CC(=O)Oc1ccccc1C(=O)O", "c1ccc2ccccc2c1", "CC(C)Cc1ccc(C(C)C(=O)O)cc1",
        "C[C@H](N)C(=O)Oc1ccccc1", "OC(C(F)(F)F)c1ccc(Cl)cc1", "CN1CCC[C@H]1c1cccnc1", "O=C(O)c1ccccc1O"]


def _analogs(n=600, seed=0):
    """Real molecules plus systematic analogs, stereoisomers (identical FPs) and ring homologs."""
    rng = np.random.default_rng(seed)
    subs = ["C", "CC", "O", "N", "F", "Cl", "OC", "C(=O)O", "C#N", "CF"]
    out = []
    for b in BASE:
        m = Chem.MolFromSmiles(b)
        out.append(b)
        for iso in rdEnumerateStereoisomers.StereoisomerEnumerator(m):
            out.append(Chem.MolToSmiles(iso))
        for a in range(m.GetNumAtoms()):
            if m.GetAtomWithIdx(a).GetTotalNumHs() == 0:
                continue
            for s in subs:
                rw = Chem.RWMol(m)
                frag = Chem.MolFromSmiles(s)
                combo = Chem.RWMol(Chem.CombineMols(rw, frag))
                combo.AddBond(a, m.GetNumAtoms(), Chem.BondType.SINGLE)
                try:
                    Chem.SanitizeMol(combo)
                    out.append(Chem.MolToSmiles(combo))
                except Exception:
                    pass
    out += ["C1CCCCC1", "C1CCCC1", "CCCCCCCCCCO", "CCCCCCCCCCCCO"]  # FP twins that are not stereoisomers
    out = list(dict.fromkeys(out))
    rng.shuffle(out)
    return out[:n]


def _fps(smiles):
    fpr = Fingerprinter(2, 4096)
    mols = [Chem.MolFromSmiles(s) for s in smiles]
    return fpr, mols, np.array([fpr.packed(m) for m in mols])


def _unique_sorted(packed):
    uniq, inv = np.unique(packed, axis=0, return_inverse=True)
    inv = inv.ravel()
    pc = np.unpackbits(uniq, axis=1).sum(1)
    order = np.argsort(pc, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(len(order))
    return uniq[order], pc[order].astype(np.uint16), rank[inv]


@needs_cuda
@pytest.mark.parametrize("rows,cols", [(8, 16), (64, 1000), (8192, 65536)])
def test_gpu_pairs_equal_bruteforce(tmp_path, rows, cols):
    _, _, packed = _fps(_analogs())
    uniq, pc, _ = _unique_sorted(packed)
    bvs = [DataStructs.CreateFromBitString("".join(map(str, np.unpackbits(r, bitorder="little")))) for r in uniq]
    ref = set()
    for i in range(len(bvs)):
        sims = DataStructs.BulkTanimotoSimilarity(bvs[i], bvs[i + 1:])
        ref |= {(i, i + 1 + j) for j, s in enumerate(sims) if 1 - s <= 0.2}
    assert ref, "test set should contain neighbours"
    search_pairs(uniq, pc, 4096, 4, 5, tmp_path, rows, cols, 10 ** 9)
    shards = load_pairs(tmp_path)
    got = set(map(tuple, np.concatenate(shards).tolist())) if shards else set()
    assert got == ref


@needs_cuda
def test_gpu_exact_boundary(tmp_path):
    """Pairs at exactly T = 0.8 are included, T just below is excluded."""
    nbits = 4096

    def vec(on):
        v = np.zeros(nbits, np.uint8)
        v[list(on)] = 1
        return np.packbits(v, bitorder="little")
    a = vec(range(40))
    b = vec(range(36))                    # 36/40 = 0.9
    c = vec(list(range(32)) + [100])      # c=32, |a|+|c|-c = 40+33-32 = 41 -> 0.78 (with a)
    d = vec(list(range(36)) + [200, 201, 202, 203, 204])   # with a: 36/(40+41-36) = 0.8 exactly
    fps = np.array([a, b, c, d])
    pc = np.unpackbits(fps, axis=1).sum(1)
    order = np.argsort(pc, kind="stable")
    fps, pc = fps[order], pc[order].astype(np.uint16)
    search_pairs(fps, pc, nbits, 4, 5, tmp_path, 2, 2, 10 ** 6)
    got = {tuple(sorted((int(order[i]), int(order[j])))) for i, j in np.concatenate(load_pairs(tmp_path))}
    assert (0, 3) in got          # exactly 0.8
    assert (0, 2) not in got      # 0.78
    assert (0, 1) in got


@needs_cuda
def test_butina_matches_rdkit(tmp_path):
    smiles = _analogs(800, seed=3)
    fpr, mols, packed = _fps(smiles)
    n = len(mols)
    bvs = [fpr.gen.GetFingerprint(m) for m in mols]
    dist = np.vstack([1 - np.array(DataStructs.BulkTanimotoSimilarity(bvs[i], bvs)) for i in range(n)])
    ref = Butina.ClusterData(dist, n, 0.2, isDistData=True)

    uniq, pc, group = _unique_sorted(packed)
    u = len(uniq)
    assert u < n, "test set should contain identical-fingerprint twins"
    mult = np.bincount(group, minlength=u)
    maxidx = np.full(u, -1)
    np.maximum.at(maxidx, group, np.arange(n))
    search_pairs(uniq, pc, 4096, 4, 5, tmp_path, 64, 128, 10 ** 9)
    indptr, indices = build_csr(load_pairs(tmp_path), u)
    cl, cent, _ = butina(indptr, indices, mult, maxidx)
    ours = [(int(maxidx[c]), set(np.flatnonzero(cl[group] == k).tolist())) for k, c in enumerate(cent)]
    assert ours == [(c[0], set(c)) for c in ref]
    assert any(len(c) > 1 for c in ref)
