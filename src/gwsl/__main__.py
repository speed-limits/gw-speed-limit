"""Analyse events from the command line: ``gwsl GW150914 --seeds 1 2 3 --out results``."""
import argparse

from .data import REVISION
from .run import analyse, save


def main(argv=None):
    parser = argparse.ArgumentParser(prog="gwsl", description="Analyse gravitational-wave events from the LVK catalogue.")
    parser.add_argument("events", nargs="+", help="event names, e.g. GW150914 or GW150914_095045")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1], help="random seeds, one run each (default 1)")
    parser.add_argument("--out", default="results", help="folder for the results (default ./results)")
    parser.add_argument("--revision", default=REVISION, help=f"revision of the dataset (default {REVISION})")
    parser.add_argument("--n-live", type=int, default=2000)
    parser.add_argument("--n-delete", type=int, default=200)
    parser.add_argument("--n-inner-per-dim", type=int, default=10)
    args = parser.parse_args(argv)
    for name in args.events:
        for seed in args.seeds:
            result, info = analyse(name, seed, args.revision, log=lambda m: print(m, flush=True), n_live=args.n_live,
                                   n_delete=args.n_delete, n_inner_per_dim=args.n_inner_per_dim)
            path = save(result, info, args.out)
            print(f"{info['event']} seed {seed}: ln Z = {result.log_evidence:.2f} +/- {result.log_evidence_error:.2f}, "
                  f"{result.n_iterations} iterations, {result.time_sampling:.0f} s sampling -> {path}", flush=True)


if __name__ == "__main__":
    main()
