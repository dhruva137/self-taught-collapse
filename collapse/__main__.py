"""python -m collapse plan --n 1000 --keep 0.9"""
import argparse

from .theory import fresh_needed, long_run

ap = argparse.ArgumentParser(prog="collapse", description="How much real data keeps a self-trained model from collapsing?")
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("plan", help="fresh data needed to keep a share of the variety")
p.add_argument("--n", type=int, required=True, help="samples per generation")
p.add_argument("--keep", type=float, default=0.9, help="share of the real variety to keep, 0 to 1")
c = sub.add_parser("check", help="variety kept in the long run for a given mix")
c.add_argument("--n", type=int, required=True)
c.add_argument("--fresh", type=float, required=True, help="share of fresh data, 0 to 1")
args = ap.parse_args()
try:
    if args.cmd == "plan":
        a = fresh_needed(args.n, args.keep)
        print(f"{a * args.n:.1f} fresh samples per generation ({a:.3%} of {args.n}) keep {args.keep:.0%} of the variety.")
    else:
        print(f"{long_run(args.fresh, args.n):.1%} of the variety survives in the long run.")
    print("This is for exact resampling. A trained network loses more: see the README.")
except ValueError as e:
    ap.error(str(e))
