"""Chemistry primitives shared by all stages: standardization, fingerprints, flags, properties.

This is the single source of truth for structure handling; the API uses the same
Standardizer so query SMILES are processed exactly like library SMILES.
"""

from __future__ import annotations

import csv
import os
import re
from pathlib import Path

import numpy as np
from rdkit import Chem, RDConfig, RDLogger, rdBase
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator
from rdkit.Chem.FilterCatalog import FilterCatalog, FilterCatalogParams
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.SaltRemover import SaltRemover

RDLogger.DisableLog("rdApp.*")

# Bump when standardization logic changes; part of every downstream cache key.
STD_VERSION = "std-v2"
RDKIT_VERSION = rdBase.rdkitVersion
FP_BIT_ORDER = "little"  # bit k of the fingerprint is (byte[k // 8] >> (k % 8)) & 1

# clean_action codes stored as uint8 in S1 output
ACTION_NONE, ACTION_DESALTED, ACTION_LARGEST_FRAGMENT = 0, 1, 2
ACTION_NAMES = {ACTION_NONE: "none", ACTION_DESALTED: "desalted",
                ACTION_LARGEST_FRAGMENT: "largest_fragment"}

DEFAULT_SALTS = Path(RDConfig.RDDataDir) / "Salts.txt"
HALOGENS = (("F_count", 9), ("Cl_count", 17), ("Br_count", 35), ("I_count", 53))

# Column names a filter.csv entry may not take (they already exist in the molecules table).
RESERVED_COLUMNS = {
    "id", "smiles", "vendors", "vendor_mask", "n_vendors", "cluster_id", "is_centroid",
    "n_merged", "merged_smiles", "mw", "logp", "pains", "pains_name",
    *(name for name, _ in HALOGENS),
}


def read_salt_patterns(path: str | os.PathLike) -> list[Chem.Mol]:
    """Parse a Salts.txt-style file: one SMARTS per line (first token), '//' comments."""
    patterns = []
    for lineno, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.split("//", 1)[0].strip()
        if not line:
            continue
        smarts = line.split()[0]
        patt = Chem.MolFromSmarts(smarts)
        if patt is None:
            raise ValueError(f"{path}:{lineno}: invalid salt SMARTS {smarts!r}")
        patterns.append(patt)
    return patterns


def _roundtrip(smiles: str) -> str | None:
    """Re-parse and re-write so the stored string is stable and guaranteed readable."""
    mol = Chem.MolFromSmiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


class StandardizeError(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class Standardizer:
    """Cleanup -> desalt (SaltRemover) -> largest fragment -> uncharge -> canonical isomeric SMILES."""

    def __init__(self, salts_file: str | os.PathLike | None = None):
        self.salt_remover = SaltRemover()  # RDKit default Salts.txt
        if salts_file:
            self.salt_remover.salts.extend(read_salt_patterns(salts_file))
        self.fragment_chooser = rdMolStandardize.LargestFragmentChooser()
        self.uncharger = rdMolStandardize.Uncharger()

    def standardize(self, mol: Chem.Mol | None) -> tuple[str, int]:
        """Return (canonical SMILES, clean_action) or raise StandardizeError(reason)."""
        if mol is None:
            raise StandardizeError("parse_error")
        if mol.GetNumAtoms() == 0:
            raise StandardizeError("empty")
        try:
            return self._standardize(mol, cleanup=True)
        except StandardizeError as e:
            if e.reason != "roundtrip_error":
                raise
        # rdMolStandardize.Cleanup turns some mesoionic rings (e.g. 1,2,3,4-oxatriazolium-5-olates)
        # into a structure RDKit cannot read back; for those, skip normalize/reionize.
        return self._standardize(mol, cleanup=False)

    def _standardize(self, mol: Chem.Mol, cleanup: bool) -> tuple[str, int]:
        try:
            if cleanup:
                mol = rdMolStandardize.Cleanup(mol)  # RemoveHs, metal disconnection, normalize, reionize
            else:
                mol = rdMolStandardize.DisconnectOrganometallics(Chem.RemoveHs(mol))
            action = ACTION_NONE
            if len(Chem.GetMolFrags(mol)) > 1:
                mol = self.salt_remover.StripMol(mol, dontRemoveEverything=True)
                action = ACTION_DESALTED
                if len(Chem.GetMolFrags(mol)) > 1:
                    mol = self.fragment_chooser.choose(mol)
                    action = ACTION_LARGEST_FRAGMENT
            if mol.GetNumAtoms() == 0:
                raise StandardizeError("empty")
            if not any(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
                raise StandardizeError("inorganic")
            smi = _roundtrip(Chem.MolToSmiles(self.uncharger.uncharge(mol)))
        except StandardizeError:
            raise
        except Exception:
            raise StandardizeError("standardize_error") from None
        if smi is None:
            raise StandardizeError("roundtrip_error")
        if not smi:
            raise StandardizeError("empty")
        return smi, action

    def from_smiles(self, smiles: str) -> tuple[str, int]:
        return self.standardize(Chem.MolFromSmiles(smiles))

    def from_molblock(self, molblock: str) -> tuple[str, int]:
        return self.standardize(Chem.MolFromMolBlock(molblock))


def chem_signature(salts_file: str | os.PathLike | None) -> dict:
    """Everything that can change standardized SMILES; part of the S1 cache key."""
    from .config import file_digest
    return {"std_version": STD_VERSION, "rdkit": RDKIT_VERSION,
            "salts_default": file_digest(DEFAULT_SALTS),
            "salts_extra": file_digest(salts_file) if salts_file else None}


class Fingerprinter:
    def __init__(self, radius: int, nbits: int):
        self.nbits = nbits
        self.gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)

    def packed(self, mol: Chem.Mol) -> np.ndarray:
        """Morgan bits packed into nbits/8 uint8 (little bit order)."""
        return np.packbits(self.gen.GetFingerprintAsNumPy(mol), bitorder=FP_BIT_ORDER)


def unpack_fp(packed: np.ndarray, nbits: int) -> np.ndarray:
    return np.unpackbits(packed, axis=-1, count=nbits, bitorder=FP_BIT_ORDER)


def parent_key(mol: Chem.Mol) -> str:
    """Compound identity used by step 6: SMILES with stereochemistry and isotope labels removed.

    Identical Morgan bit fingerprints merge only when this matches, so stereoisomers and
    13C/15N/2H-labelled forms merge, but ring/chain homologs (same bits, different counts) do not.
    """
    m = Chem.Mol(mol)
    Chem.RemoveStereochemistry(m)
    for atom in m.GetAtoms():
        atom.SetIsotope(0)
    m = Chem.RemoveHs(m)  # former [2H] atoms are plain H now and become implicit
    return Chem.MolToSmiles(m, isomericSmiles=False)


# ---------------------------------------------------------------------------
# Substructure flags and properties
# ---------------------------------------------------------------------------

_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,62}$")


def filter_column_name(structure: str) -> str:
    """Same convention as cmpdlib.core.filters.load_custom_filters: lowercase, spaces -> '_'."""
    name = structure.strip().lower().replace(" ", "_")
    if not _NAME_RE.match(name):
        raise ValueError(f"filter name {structure!r} does not give a valid column name")
    if name in RESERVED_COLUMNS:
        raise ValueError(f"filter name {structure!r} collides with a built-in column")
    return name


def compile_smarts(smarts: str) -> Chem.Mol:
    """Parse a SMARTS pattern; ValueError if RDKit rejects it (RDKit logging is off, so no detail)."""
    patt = Chem.MolFromSmarts(smarts.strip()) if smarts and smarts.strip() else None
    if patt is None:
        raise ValueError(f"invalid SMARTS {smarts!r}")
    return patt


def load_custom_filters(csv_path: str | os.PathLike) -> list[tuple[str, str]]:
    """Read filter.csv (columns Structure, SMARTS) -> [(column_name, smarts)]; validates SMARTS."""
    out: list[tuple[str, str]] = []
    with open(csv_path, newline="") as fh:
        for row in csv.DictReader(fh):
            structure, smarts = (row.get("Structure") or "").strip(), (row.get("SMARTS") or "").strip()
            if not structure and not smarts:
                continue
            name = filter_column_name(structure)
            try:
                compile_smarts(smarts)
            except ValueError:
                raise ValueError(f"invalid SMARTS for {structure!r}: {smarts!r}") from None
            if name in {n for n, _ in out}:
                raise ValueError(f"duplicate filter name {name!r}")
            out.append((name, smarts))
    return out


class Featurizer:
    """MW, LogP, halogen counts, PAINS and custom SMARTS flags for one molecule."""

    def __init__(self, custom_filters: list[tuple[str, str]]):
        self.custom = [(name, Chem.MolFromSmarts(smarts)) for name, smarts in custom_filters]
        params = FilterCatalogParams()
        params.AddCatalog(FilterCatalogParams.FilterCatalogs.PAINS)
        self.pains = FilterCatalog(params)

    @staticmethod
    def columns(custom_filters: list[tuple[str, str]]) -> list[tuple[str, str]]:
        """(column, sqlite type) in the order featurize() returns values."""
        cols = [("mw", "REAL"), ("logp", "REAL")]
        cols += [(name, "INTEGER") for name, _ in HALOGENS]
        cols += [("pains", "INTEGER"), ("pains_name", "TEXT")]
        cols += [(name, "INTEGER") for name, _ in custom_filters]
        return cols

    def featurize(self, mol: Chem.Mol) -> tuple:
        counts = {z: 0 for _, z in HALOGENS}
        for atom in mol.GetAtoms():
            z = atom.GetAtomicNum()
            if z in counts:
                counts[z] += 1
        match = self.pains.GetFirstMatch(mol)
        return (
            Descriptors.MolWt(mol),
            Crippen.MolLogP(mol),
            *(counts[z] for _, z in HALOGENS),
            int(match is not None),
            match.GetDescription() if match is not None else None,
            *(int(mol.HasSubstructMatch(patt)) for _, patt in self.custom),
        )
