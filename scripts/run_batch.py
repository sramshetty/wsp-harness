"""Run a plan of agent and control runs one after another, then write one table of their results.

    python scripts/run_batch.py plan.json            # run what is not yet there, then summarize
    python scripts/run_batch.py --summarize ROOT     # only rebuild ROOT/summary.md and summary.json

The plan format is described in wsp/harness/batch.py. Each run's output goes to ROOT/<name>.log. A run that fails does
not stop the batch; it is listed at the end and the exit code is 1."""

import argparse
import json
import os
import subprocess
import sys
import time


def write_summary(root):
    from wsp.harness import batch

    rows = batch.summarize(root)
    json.dump(rows, open(os.path.join(root, "summary.json"), "w"), indent=1)
    table = batch.markdown(rows)
    open(os.path.join(root, "summary.md"), "w").write(table)
    print(table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("plan", nargs="?", help="a plan file (JSON)")
    parser.add_argument("--summarize", metavar="ROOT", help="only summarize the run folders under ROOT")
    parser.add_argument("--dry-run", action="store_true", help="print the commands and run nothing")
    args = parser.parse_args()
    if bool(args.plan) == bool(args.summarize):
        parser.error("give a plan file or --summarize ROOT")
    if args.summarize:
        write_summary(os.path.expanduser(args.summarize))
        return

    from wsp.harness import batch

    plan = batch.load_plan(args.plan)
    root = os.path.abspath(os.path.expanduser(plan["root"]))
    scripts_dir = os.path.dirname(os.path.abspath(__file__))
    os.makedirs(root, exist_ok=True)
    failed = []
    for run in plan["runs"]:
        command = [sys.executable, *batch.command_for(run, root, plan.get("defaults"), scripts_dir)]
        if args.dry_run:
            print(" ".join(command))
            continue
        if os.path.exists(os.path.join(root, run["name"])):
            print(f"{run['name']}: the folder exists, skipped", flush=True)
            continue
        start = time.time()
        with open(os.path.join(root, run["name"] + ".log"), "w") as log:
            code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
        print(f"{run['name']}: exit code {code} after {time.time() - start:.0f} s", flush=True)
        if code:
            failed.append(run["name"])
    if args.dry_run:
        return
    write_summary(root)
    if failed:
        sys.exit(f"failed runs (see their .log files): {failed}")


if __name__ == "__main__":
    main()
