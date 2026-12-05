"""Command-line entry point.

    bondpricer price    --input quotes.csv [--curve curve.csv --curve-date D] [--mode fast|reference]
    bondpricer generate --out data/ --bonds N --quotes M --seed S
    bondpricer bench    [--quotes M]
    bondpricer demo     # end-to-end: generate -> price -> bench (used by `make run`)
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

from . import bench
from .datagen import SETTLEMENT, write_dataset
from .engine import OUTPUT_FIELDS, load_curve, parse_quotes, price_batch, write_rows


def cmd_price(args) -> int:
    t0 = time.perf_counter()
    quotes, rejected = parse_quotes(args.input)
    curve = load_curve(args.curve, date.fromisoformat(args.curve_date)) if args.curve else None
    res = price_batch(quotes, mode=args.mode, curve=curve)
    rejected += res.rejected
    out = Path(args.out)
    write_rows(out, res.rows, OUTPUT_FIELDS)
    rej_path = out.with_name(out.stem + "_rejected.csv")
    write_rows(rej_path, rejected, ["row", "bond_id", "error"])
    summary = {
        "priced": len(res.rows),
        "rejected": len(rejected),
        "output": str(out),
        "rejected_output": str(rej_path),
        "wall_s": round(time.perf_counter() - t0, 3),
        "engine_timings": {k: (round(v, 4) if isinstance(v, float) else v) for k, v in res.timings.items()},
    }
    print(json.dumps(summary, indent=2))
    return 0


def cmd_generate(args) -> int:
    q, c = write_dataset(args.out, args.bonds, args.quotes, args.seed)
    print(f"wrote {q} and {c}")
    return 0


def cmd_bench(args) -> int:
    print(json.dumps(bench.run(n_quotes=args.quotes, n_bonds=args.bonds, seed=args.seed), indent=2))
    return 0


def cmd_demo(args) -> int:
    print("== 1/3 pricing committed sample data ==")
    cmd_price(argparse.Namespace(input="data/sample_quotes.csv", curve="data/sample_curve.csv",
                                 curve_date=SETTLEMENT.isoformat(), mode="fast", out="out/sample_results.csv"))
    print("\n== 2/3 reference (Decimal) path on the same data ==")
    cmd_price(argparse.Namespace(input="data/sample_quotes.csv", curve=None, curve_date=None,
                                 mode="reference", out="out/sample_results_reference.csv"))
    print(f"\n== 3/3 benchmark: {args.quotes} synthetic quotes ==")
    return cmd_bench(argparse.Namespace(quotes=args.quotes, bonds=5_000, seed=7))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="bondpricer")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("price", help="price a CSV of quotes")
    pp.add_argument("--input", required=True)
    pp.add_argument("--out", default="out/results.csv")
    pp.add_argument("--mode", choices=["fast", "reference"], default="fast")
    pp.add_argument("--curve")
    pp.add_argument("--curve-date", default=SETTLEMENT.isoformat())
    pp.set_defaults(func=cmd_price)

    pg = sub.add_parser("generate", help="write a seeded synthetic dataset")
    pg.add_argument("--out", default="data/generated")
    pg.add_argument("--bonds", type=int, default=1_000)
    pg.add_argument("--quotes", type=int, default=10_000)
    pg.add_argument("--seed", type=int, default=7)
    pg.set_defaults(func=cmd_generate)

    pb = sub.add_parser("bench", help="throughput / latency / parity benchmark")
    pb.add_argument("--quotes", type=int, default=100_000)
    pb.add_argument("--bonds", type=int, default=5_000)
    pb.add_argument("--seed", type=int, default=7)
    pb.set_defaults(func=cmd_bench)

    pd = sub.add_parser("demo", help="end-to-end run used by `make run`")
    pd.add_argument("--quotes", type=int, default=100_000)
    pd.set_defaults(func=cmd_demo)

    args = p.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
