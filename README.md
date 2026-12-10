# vendorlib: compiled vendor screening library

Compiles the Enamine, Molport and Mcule screening collections into one deduplicated, clustered and annotated SQLite library. A web UI filters and exports the library and updates it from new vendor files.

## Pipeline

| Stage | What it does |
|---|---|
| S1 ingest (per vendor) | Reads SDF or SMILES tables and keeps only structures. Standardizes each one: RDKit `Cleanup`, then desalting with `SaltRemover` (RDKit `Salts.txt` plus optional `salts_file`), then largest fragment for leftover mixtures, then `Uncharger`, then canonical isomeric SMILES. Rejects go to `rejects.parquet`. |
| S2 dedup | Exact-SMILES dedup across vendors. Vendor sources are OR'd into `vendor_mask`. |
| S3 fingerprints | Morgan radius 2, 4096 bits, no chirality, packed. Identical fingerprints are grouped. |
| S4 neighbors (GPU) | All pairs with Tanimoto ≥ 0.8, computed exactly with an integer test in an fp16 matmul. Resumable. |
| S5 Butina | Taylor-Butina clustering, identical to `rdkit.ML.Cluster.Butina.ClusterData(..., 0.2, isDistData=True)` run on every molecule. Checked by an independent certificate. |
| S6 collapse | Within each cluster, molecules with similarity = 1 (identical fingerprints) that are the same compound once stereochemistry and isotope labels are removed collapse to one representative, and their vendors are merged. Stereoisomers and ¹³C/¹⁵N/²H-labelled forms merge; ring and chain homologs that happen to share every Morgan bit (cyclopentane and cyclohexane, crown ethers) stay separate rows. The representative is an unlabelled form if there is one, then the centroid, then the most vendors, then the shortest SMILES. Removed SMILES go to `merged_smiles` and `merged_members`. |
| S7 props | `filter.csv` SMARTS flags, PAINS (A+B+C) flag and name, F/Cl/Br/I counts, MW (`Descriptors.MolWt`), LogP (`Crippen.MolLogP`). `filter.csv` includes `ring` (`[R]`, any ring), and its `vinyl ketone` SMARTS excludes 1,3-dicarbonyl enols. |
| S8 export | `library.db` plus `fingerprints.npy` (row = `molecules.id - 1`). |

Each stage's output lives in `work/stages/<stage>/<key>/`. The key hashes the stage's parameters and its inputs, so only stages whose inputs changed rerun. Replacing one vendor file re-ingests only that vendor. Editing `filter.csv` reruns only S7 and S8.

## Usage

```bash
python -m vendorlib run                      # build or update; publishes output/library.db
python -m vendorlib run --subset 20000       # quick test build -> output/subset/library.db
python -m vendorlib run --force s7           # recompute a stage (s1..s8, s1:<Vendor>, all)
python -m vendorlib estimate                 # S1-S3, then predict GPU pair count and runtime
python -m vendorlib verify                   # independent checks of the published build
python -m vendorlib status                   # recent runs and stage progress
python -m vendorlib serve                    # web UI and API on http://127.0.0.1:8000 (API docs at /docs)
python -m pytest tests -q                    # tests (GPU tests skip without CUDA)
```

## Web UI

Build it once, then start the server:

```bash
cd frontend && npm install && npm run build && cd ..
python -m vendorlib serve                    # open http://127.0.0.1:8000
```

For UI development, run `npm run dev` in `frontend/` (port 5173, forwards `/api` to port 8000) next to `python -m vendorlib serve`.

**Browse and export.**
- Filter by MW and logP. Drag a rectangle on the MW × logP map of the whole library, or type the limits.
- Exclude or require PAINS, each `filter.csv` structure and each halogen.
- Filter by vendors.
- Add your own SMARTS patterns. A SMARTS search runs in the background over the molecules that pass the other filters. On the full library this takes about a minute.
- The page shows the match count and a preview, 48 molecules at a time. By default the preview shows cluster representatives, so it isn't a page of near-duplicates.
- Click a molecule for its merged stereoisomers and its cluster.
- Download the full match set, or only the representatives, as a streamed CSV. The CSV has every column except `vendor_mask`.

**Update the library.**
1. Choose a vendor whose files a new release replaces, or name a new vendor.
2. Upload files or paste a download link. The server detects each file's format from its content, not its name:
   - SDF (V2000 or V3000)
   - SMILES files
   - CSV, TSV and semicolon-separated tables, with quoted fields
   - Excel `.xlsx` (it picks the sheet that has a SMILES column)
   - any of these gzipped (`.gz`) or in a `.zip`

   For tables it finds the delimiter, the header row and the SMILES column. Each file is converted into a form S1 already reads:
   - SDF stays SDF.
   - Tables become `smiles<TAB>source` TSV.

   The conversion does no chemistry, so S1 still does all cleaning and canonicalization.
3. Check the review. It shows how the file was read and runs 1,000 sample records through the same standardizer S1 uses, showing what will be desalted or skipped. If the SMILES column, delimiter, header or sheet was guessed wrong, change it and the file is read again.
4. Apply. This points the vendor's entry in `config/vendors.yaml` at the converted files. A replaced vendor keeps its position and `enabled` setting. The previous file is copied to `config/backups/` first.
5. Rebuild. The page shows which stages will rerun and how long the last build took. Builds are started by hand, so several vendor updates can share one GPU run. A test build (first N records per vendor) publishes to `output/subset/`.

Uploads live in `data_root/uploads/<id>/`:
- `raw/` holds the files as received.
- `canonical/` holds the converted files.

Converted files are never rewritten; reading a file again with other settings creates a new version. The API refuses to delete an upload whose files `vendors.yaml` or a running build still uses.

Download links must be direct http(s) links. Links that need a login, and hosts that resolve to loopback, link-local or other reserved addresses, are refused.

To update a vendor without the UI, put the new release under `data_root` and change its `files` in `config/vendors.yaml`, or call `PUT /api/v1/vendors/{name}`. Then run the pipeline again. To add a vendor that way, add an entry: `format: sdf`, or `format: table` with `delimiter`, `header` and `smiles_column` (a column name or a 0-based index).

## Output tables (`output/library.db`)

| Table | Contents |
|---|---|
| `molecules` | One row per final molecule: `smiles`, `vendors` (`Enamine\|Mcule`), `vendor_mask`, `cluster_id`, `is_centroid`, `n_merged`, `merged_smiles`, `mw`, `logp`, `F_count`…`I_count`, `pains`, `pains_name`, plus one 0/1 column per `filter.csv` row. |
| `merged_members` | SMILES removed in step 6, with their own vendors and the `mol_id` they were merged into. |
| `clusters` | `centroid_id`, size after and before step 6. |
| `vendors` | Per-vendor counts: `n_records`, `n_valid`, `n_unique`, `n_final`. |
| `filter_defs` | Definitions of the flags. |
| `stats` | Ingest and reject counts, vendor overlap, cluster histogram, merge QC. |
| `build_info` | Provenance: RDKit version, parameters, stage keys. |

`id` and `cluster_id` are reassigned on every build. Use `smiles` as the stable key across builds.

## API (`/api/v1`)

| Area | Endpoints |
|---|---|
| Vendors | `GET/POST /vendors`, `PUT/DELETE /vendors/{name}`, `POST /vendors/{name}/preview` |
| Uploads | `POST /uploads` (files declared, or a `url`), `PUT /uploads/{id}/files/{name}` (raw file body), `GET /uploads`, `GET /uploads/{id}`, `POST /uploads/{id}/process` (read again with overrides), `POST /uploads/{id}/apply`, `DELETE /uploads/{id}` |
| Runs | `GET /plan` (what a rebuild would rerun), `POST /runs` (starts a background build; 409 if one is active), `GET /runs`, `GET /runs/{id}`, `POST /runs/{id}/cancel`, `GET /runs/{id}/log` |
| Library | `GET /libraries`, `/library`, `/stats`, `/filters`, `/histogram`, `/molecules`, `/molecules/count`, `/molecules/export.csv`, `/molecules/{id}`, `/molecules/lookup?smiles=`, `/clusters/{id}`, `/depict.svg?smiles=` |
| SMARTS search | `GET /smarts/validate`, `POST /queries` (background job), `GET /queries/{id}/molecules`, `GET /queries/{id}/export.csv` |
| Jobs | `GET /jobs/{id}`, `POST /jobs/{id}/cancel`, `GET /jobs/{id}/log` |

`/molecules`, `/molecules/count` and `/molecules/export.csv` take the same filters:
- `vendors`, with `vendor_mode` set to `any`, `all` or `only`
- `mw_min`, `mw_max`, `logp_min`, `logp_max`
- `exclude` and `require`, which take flag names, e.g. `pains,epoxide,Br_count`. `require=ring` drops acyclic molecules; `exclude=ring` keeps only them.
- `centroids_only`
- `cluster_id`

Pages are fetched with `after_id` and `limit`.

The server binds to 127.0.0.1 and has no login. Requests with a `Host` header outside `api.allowed_hosts` are rejected. So are state-changing requests from a web page on another origin, unless that origin is listed in `api.cors_origins`. Long work runs in background processes (`python -m vendorlib run` and `python -m vendorlib job <id>`), and their progress is kept in `work/state.db`.
