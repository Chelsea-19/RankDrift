"""Unified command-line interface for RankDrift."""

import argparse
import json
from . import __version__, audit, demo, forecast, joint, trial


def preflight(args):
    try:
        table = audit.load_csv(args.csv)
        _, masks, _ = audit.arrays(table)
    except (OSError, ValueError) as exc:
        raise SystemExit(f"Input rejected: {exc}") from None
    print(json.dumps({
        "rows": len(table),
        "groups": int(table.group.nunique()),
        "clusters": int(table.cluster.nunique()),
        "mixed_positives": int(masks[0].sum()),
        "mixed_negatives": int(masks[1].sum()),
        "negative_only_controls": int(masks[2].sum()),
    }, sort_keys=True))


def build_parser():
    parser = argparse.ArgumentParser(
        prog="rankdrift",
        description="Audit binary predictor rankings across control mixtures and lock drift forecasts.",
    )
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    validate = sub.add_parser("preflight", help="Validate a paired audit CSV without fitting")
    validate.add_argument("csv")
    validate.set_defaults(_handler=preflight)

    p_demo = sub.add_parser(
        "demo", help="Run all three workflows on synthetic observations"
    )
    demo.add_arguments(p_demo)
    p_demo.set_defaults(_handler=lambda args, p=p_demo: demo.run_cli(args, parser=p))

    p_audit = sub.add_parser(
        "audit", help="Audit a pair of scores across control mixtures"
    )
    audit.add_arguments(p_audit)
    p_audit.set_defaults(_handler=lambda args: audit.run_cli(args))

    p_joint = sub.add_parser(
        "joint", help="Certify pairwise rankings jointly across multiple scores"
    )
    joint.add_arguments(p_joint)
    p_joint.set_defaults(_handler=lambda args: joint.run_cli(args))

    p_forecast = sub.add_parser(
        "forecast", help="Forecast unlabeled target ranking drift without a receipt"
    )
    forecast.add_arguments(p_forecast)
    p_forecast.set_defaults(_handler=lambda args: forecast.run_cli(args))

    p_trial = sub.add_parser(
        "trial", help="Commit a locked forecast receipt and evaluate after label release"
    )
    trial.add_arguments(p_trial)
    p_trial.set_defaults(_handler=lambda args, p=p_trial: trial.run_cli(args, parser=p))

    return parser


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    args._handler(args)


if __name__ == "__main__":
    main()
