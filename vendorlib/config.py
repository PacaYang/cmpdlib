"""Configuration models, YAML load/save, and content-key hashing for stages."""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import tempfile
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, Field, field_validator

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = PROJECT_ROOT / "config" / "vendors.yaml"
MAX_VENDORS = 32  # vendor_mask is uint32
VENDOR_NAME = r"^[A-Za-z][A-Za-z0-9_-]{0,39}$"


class VendorSpec(BaseModel):
    name: str = Field(pattern=VENDOR_NAME)
    format: Literal["sdf", "table"]
    files: list[str] = Field(min_length=1)
    delimiter: str = "\t"
    header: bool = False
    smiles_column: int | str = 0
    enabled: bool = True

    def ingest_params(self) -> dict:
        """Fields that change how records are read (part of the S1 cache key)."""
        return {"format": self.format, "delimiter": self.delimiter,
                "header": self.header, "smiles_column": self.smiles_column}


class PipelineParams(BaseModel):
    similarity_cutoff: float = Field(0.8, gt=0.0, le=1.0)
    fp_radius: int = Field(2, ge=1, le=6)
    fp_bits: int = Field(4096, ge=64)
    workers: int = Field(14, ge=1)
    row_block: int = Field(8192, ge=8)
    col_block: int = Field(65536, ge=8)
    pair_budget: int = Field(3_000_000_000, ge=1)
    sdf_block_bytes: int = 32 * 1024 * 1024
    table_chunk_lines: int = 50_000

    @field_validator("fp_bits")
    @classmethod
    def _multiple_of_64(cls, v: int) -> int:
        if v % 64:
            raise ValueError("fp_bits must be a multiple of 64")
        return v

    def cutoff_fraction(self) -> Fraction:
        return Fraction(self.similarity_cutoff).limit_denominator(1000)


class ApiParams(BaseModel):
    host: str = "127.0.0.1"
    port: int = 8000
    cors_origins: list[str] = []
    # Host headers the API answers to (blocks DNS rebinding); the port is not part of the match.
    allowed_hosts: list[str] = ["127.0.0.1", "localhost"]
    max_upload_bytes: int = Field(64 * 1024 ** 3, ge=1)


class Config(BaseModel):
    data_root: Path
    work_dir: Path = Path("work")
    output_dir: Path = Path("output")
    filters_csv: Path = Path("filter.csv")
    salts_file: Path | None = None
    vendors: list[VendorSpec]
    pipeline: PipelineParams = PipelineParams()
    api: ApiParams = ApiParams()

    @field_validator("vendors")
    @classmethod
    def _unique_names(cls, v: list[VendorSpec]) -> list[VendorSpec]:
        names = [s.name for s in v]
        if len(set(names)) != len(names):
            raise ValueError("vendor names must be unique")
        if len(v) > MAX_VENDORS:
            raise ValueError(f"at most {MAX_VENDORS} vendors are supported")
        return v

    # ---- path helpers -------------------------------------------------
    def path(self, p: Path | str) -> Path:
        p = Path(p)
        return p if p.is_absolute() else (self.data_root / p)

    @property
    def work(self) -> Path:
        return self.path(self.work_dir)

    @property
    def output(self) -> Path:
        return self.path(self.output_dir)

    @property
    def state_db(self) -> Path:
        return self.work / "state.db"

    def enabled_vendors(self) -> list[VendorSpec]:
        return [v for v in self.vendors if v.enabled]

    def vendor(self, name: str) -> VendorSpec:
        for v in self.vendors:
            if v.name == name:
                return v
        raise KeyError(name)

    def resolve_files(self, spec: VendorSpec) -> list[Path]:
        """Expand a vendor's globs into a sorted, de-duplicated list of files under data_root."""
        out: set[Path] = set()
        for pattern in spec.files:
            for hit in glob.glob(str(self.path(pattern))):
                p = Path(hit).resolve()
                if p.is_file():
                    out.add(p)
        return sorted(out)

    def check_under_data_root(self, pattern: str) -> None:
        """Reject patterns that escape data_root (used for API-submitted paths)."""
        root = self.data_root.resolve()
        target = Path(os.path.normpath(self.path(pattern)))
        if root != target and root not in target.parents:
            raise ValueError(f"path {pattern!r} is outside data_root {root}")


def load_config(path: Path | str = DEFAULT_CONFIG) -> Config:
    with open(path) as fh:
        return Config.model_validate(yaml.safe_load(fh))


def save_config(cfg: Config, path: Path | str = DEFAULT_CONFIG) -> None:
    """Write YAML atomically (tmp file + rename) so readers never see a partial file.

    The previous file is copied to backups/ next to it first (rewriting drops YAML comments).
    """
    path = Path(path)
    data = cfg.model_dump(mode="json")
    if path.exists():
        backups = path.parent / "backups"
        backups.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
        shutil.copy2(path, backups / f"{path.stem}-{stamp}{path.suffix}")
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".vendors-", suffix=".yaml")
    try:
        with os.fdopen(fd, "w") as fh:
            yaml.safe_dump(data, fh, sort_keys=False, allow_unicode=True)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def stable_hash(obj, length: int = 16) -> str:
    blob = json.dumps(obj, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:length]


def file_digest(path: Path | str | None) -> str | None:
    if path is None:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def file_signature(path: Path) -> dict:
    st = path.stat()
    return {"path": str(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
