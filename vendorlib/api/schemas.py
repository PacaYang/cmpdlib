"""Response/request models; these define the OpenAPI contract the frontend codes against."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..chem import HALOGENS
from ..config import VendorSpec


class VendorOut(VendorSpec):
    resolved_files: list[str] = []
    total_bytes: int = 0
    last_build: dict[str, Any] | None = None


class PreviewRecord(BaseModel):
    smiles: str | None = None
    locator: str | None = None
    input: str | None = None
    reject: str | None = None


class RunRequest(BaseModel):
    force: list[str] = Field(default_factory=list, description="stages to recompute: s1..s8, s1:<Vendor>, all")
    until: str | None = Field(None, description="stop after this stage")
    subset: int | None = Field(None, ge=1, description="first N records per vendor (test build)")


class StageOut(BaseModel):
    stage: str
    key: str | None
    status: str
    progress: float | None
    message: str | None = None
    summary: dict[str, Any] | None = None
    started_at: str | None = None
    finished_at: str | None = None


class RunOut(BaseModel):
    run_id: str
    status: str
    pid: int | None = None
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    options: dict[str, Any] | None = None
    output_db: str | None = None
    error: str | None = None
    stages: list[StageOut] = []


class MoleculeOut(BaseModel):
    id: int
    smiles: str
    vendors: list[str]
    n_vendors: int
    cluster_id: int
    is_centroid: bool
    n_merged: int
    merged_smiles: list[str]
    mw: float
    logp: float
    halogens: dict[str, int]
    pains: bool
    pains_name: str | None
    flags: dict[str, bool] = Field(description="custom filter.csv flags")


class MergedMemberOut(BaseModel):
    smiles: str
    vendors: list[str]


class MoleculeDetail(MoleculeOut):
    merged_members: list[MergedMemberOut] = []


class MoleculePage(BaseModel):
    items: list[MoleculeOut]
    next_after_id: int | None


class ClusterOut(BaseModel):
    cluster_id: int
    centroid_id: int
    n_molecules: int
    n_before_collapse: int
    members: list[MoleculeOut]


class LookupOut(BaseModel):
    query: str
    standardized: str | None
    match: str | None = Field(None, description="molecule | merged_member | null")
    molecule: MoleculeDetail | None = None
    error: str | None = None


class JobOut(BaseModel):
    job_id: str
    kind: str = Field(description="smarts | upload")
    status: str
    pid: int | None = None
    created_at: str | None = None
    started_at: str | None = None
    finished_at: str | None = None
    params: dict[str, Any] | None = None
    progress: float | None = None
    message: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


class UploadOut(BaseModel):
    """Contents of uploads/<id>/upload.json plus its job and what references its files."""
    model_config = ConfigDict(extra="allow")
    upload_id: str
    created_at: str
    vendor: str
    new_vendor: bool
    status: str = Field(description="awaiting_files | uploaded | queued | processing | ready | failed")
    source: dict[str, Any]
    files: list[dict[str, Any]] = []
    format: str | None = None
    n_records: int | None = None
    error: str | None = None
    applied: dict[str, Any] | None = None
    job: JobOut | None = None
    used_by: list[str] = []


HALOGEN_COLS = [name for name, _ in HALOGENS]


def molecule_from_row(row: dict, custom_flags: list[str]) -> dict:
    out = {
        "id": row["id"], "smiles": row["smiles"],
        "vendors": row["vendors"].split("|") if row["vendors"] else [],
        "n_vendors": row["n_vendors"], "cluster_id": row["cluster_id"],
        "is_centroid": bool(row["is_centroid"]), "n_merged": row["n_merged"],
        "merged_smiles": row["merged_smiles"].split("|") if row.get("merged_smiles") else [],
        "mw": row["mw"], "logp": row["logp"],
        "halogens": {c: row[c] for c in HALOGEN_COLS},
        "pains": bool(row["pains"]), "pains_name": row["pains_name"],
        "flags": {c: bool(row[c]) for c in custom_flags},
    }
    if "merged_members" in row:
        out["merged_members"] = [{"smiles": m["smiles"], "vendors": m["vendors"].split("|")}
                                 for m in row["merged_members"]]
    return out
