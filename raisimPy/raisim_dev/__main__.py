"""RaiSim model checks, recordings and validation."""
import argparse
import json
import os
import sys
import xml.etree.ElementTree as ET


def main(output):
    cli = argparse.ArgumentParser(prog="python -m raisim_dev", description=__doc__)
    commands = cli.add_subparsers(dest="action", required=True)
    for name, help_text in (("validate", "Check URDF or MJCF and initial contacts"),
                            ("health", "Compare default and half-step rollouts"),
                            ("diagnose", "List import differences without loading the model")):
        sub = commands.add_parser(name, help=help_text)
        sub.add_argument("model")
        if name != "diagnose":
            sub.add_argument("--mass-ratio", type=float, default=1000.)
            sub.add_argument("--tolerance", type=float, default=1e-5, help="Penetration threshold in metres")
        if name == "validate":
            sub.add_argument("--static-only", action="store_true", help="Skip loading and collision detection")
        if name == "health":
            sub.add_argument("--steps", type=int, default=250)
    sub = commands.add_parser("simplify", help="Fit collision primitives in a new URDF beside the original")
    sub.add_argument("model")
    sub.add_argument("output")
    sub.add_argument("--budget", required=True, type=float, help="Maximum distance error in metres")
    sub = commands.add_parser("record", help="Record a model from initial conditions")
    sub.add_argument("model")
    sub.add_argument("output")
    sub.add_argument("--steps", type=int, default=250)
    sub.add_argument("--dt", type=float)
    sub.add_argument("--asset-root", help="Allowed enclosing directory for relative mesh references")
    sub = commands.add_parser("replay", help="Replay trusted data and find the first differing step")
    sub.add_argument("file")
    sub.add_argument("--atol", type=float, default=0.)
    sub = commands.add_parser("gallery", help="Write the physics validation gallery to a new HTML file")
    sub.add_argument("output")
    args = cli.parse_args()
    os.dup2(2, 1)
    try:
        if args.action in ("validate", "health"):
            from .model import check_model
            if args.action == "health" and args.steps < 1:
                raise ValueError("Health requires positive steps")
            report = check_model(args.model, mass_ratio=args.mass_ratio, tolerance=args.tolerance,
                                 static_only=getattr(args, "static_only", False), steps=getattr(args, "steps", 0))
        elif args.action == "diagnose":
            from .diagnostics import diagnostics
            from .model import read_model
            report = {"issues": diagnostics(read_model(args.model))}
        elif args.action == "simplify":
            from .simplify import simplify
            report = simplify(args.model, args.output, args.budget)
        elif args.action == "record":
            from .recording import record
            report = record(args.model, args.output, args.steps, asset_root=args.asset_root, dt=args.dt)
        elif args.action == "replay":
            from .recording import replay
            report = replay(args.file, args.atol)
        else:
            from .gallery import gallery
            report = gallery(args.output)
        print(json.dumps(report, indent=2, allow_nan=False), file=output)
        return int(report.get("matched") is False or any(i["severity"] == "error" for i in report.get("issues", [])))
    except (OSError, ValueError, TypeError, KeyError, ImportError, RuntimeError, ET.ParseError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2


if __name__ == "__main__":
    # Native loader messages go to stdout. Keep the CLI report machine-readable.
    with os.fdopen(os.dup(1), "w", encoding="utf-8") as output:
        sys.exit(main(output))
