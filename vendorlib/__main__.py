"""CLI: python -m vendorlib {run,estimate,verify,status,job,serve} [options]"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import DEFAULT_CONFIG, load_config


def _setup_logging(verbose: bool = False) -> None:
    logging.basicConfig(level=logging.DEBUG if verbose else logging.INFO,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")


def cmd_run(args) -> int:
    from .runner import Runner
    cfg = load_config(args.config)
    runner = Runner(cfg, run_id=args.run_id, force=set(args.force or ()), until=args.until,
                    subset=args.subset, config_path=args.config)
    result = runner.run()
    print(json.dumps(result, indent=1))
    return 0


def cmd_estimate(args) -> int:
    import numpy as np
    from .runner import Runner
    from .stages.s4_neighbors import estimate
    cfg = load_config(args.config)
    runner = Runner(cfg, run_id=args.run_id, until="s3", subset=args.subset)
    runner.run()
    s3 = runner.dirs["s3"]
    pp = cfg.pipeline
    frac = pp.cutoff_fraction()
    est = estimate(np.load(s3 / "fp_unique.npy", mmap_mode="r"), np.load(s3 / "pc_unique.npy"),
                   pp.fp_bits, frac.numerator, frac.denominator, pp.row_block, pp.col_block,
                   sample=args.sample)
    est["csr_ram_gb"] = round(est["est_pairs"] * 2 * 4 / 1e9, 2)
    print(json.dumps(est, indent=1))
    return 0


def cmd_verify(args) -> int:
    from .verify import verify
    cfg = load_config(args.config)
    report = verify(cfg, subset=args.subset, n_check=args.n_check)
    print(json.dumps(report, indent=1, default=str))
    return 0 if report["ok"] else 1


def cmd_status(args) -> int:
    from .state import StateDB
    cfg = load_config(args.config)
    st = StateDB(cfg.state_db)
    st.reap_dead()
    runs = st.list_runs(args.limit)
    for r in runs:
        print(f"{r['run_id']}  {r['status']:<9}  started {r['started_at'] or '-'}  "
              f"finished {r['finished_at'] or '-'}  {r.get('error') or ''}")
    if runs:
        last = st.get_run(runs[0]["run_id"])
        for s in last["stages"]:
            print(f"    {s['stage']:<14} {s['status']:<9} {100 * (s['progress'] or 0):5.1f}%  {s['message'] or ''}")
    return 0


def cmd_job(args) -> int:
    from .jobs import run_job
    return run_job(load_config(args.config), args.config, args.job_id)


def cmd_serve(args) -> int:
    import uvicorn
    from .api.app import create_app
    cfg = load_config(args.config)
    uvicorn.run(create_app(args.config), host=args.host or cfg.api.host, port=args.port or cfg.api.port)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="vendorlib", description=__doc__)
    ap.add_argument("--config", default=str(DEFAULT_CONFIG), help="path to vendors.yaml")
    ap.add_argument("-v", "--verbose", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("run", help="run (or resume) the pipeline")
    p.add_argument("--run-id")
    p.add_argument("--force", action="append", metavar="STAGE",
                   help="recompute a stage even if cached (s1..s8, s1:<Vendor>, or all); repeatable")
    p.add_argument("--until", metavar="STAGE", help="stop after this stage (default s8)")
    p.add_argument("--subset", type=int, metavar="N", help="only the first N records per vendor (test build)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser("estimate", help="run S1-S3 and estimate S4 pair count / runtime")
    p.add_argument("--run-id")
    p.add_argument("--sample", type=int, default=20000)
    p.add_argument("--subset", type=int)
    p.set_defaults(func=cmd_estimate)

    p = sub.add_parser("verify", help="check the published library against stage outputs")
    p.add_argument("--subset", action="store_true", help="verify output/subset/library.db")
    p.add_argument("--n-check", type=int, default=1000)
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("status", help="list recent runs")
    p.add_argument("--limit", type=int, default=10)
    p.set_defaults(func=cmd_status)

    p = sub.add_parser("job", help="execute a queued background job (started by the API)")
    p.add_argument("job_id")
    p.set_defaults(func=cmd_job)

    p = sub.add_parser("serve", help="start the HTTP API and web UI")
    p.add_argument("--host")
    p.add_argument("--port", type=int)
    p.set_defaults(func=cmd_serve)

    args = ap.parse_args(argv)
    _setup_logging(args.verbose)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
