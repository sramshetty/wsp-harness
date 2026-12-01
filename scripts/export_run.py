"""Publish a finished run under `runs/`: its inputs, its final edit, its scores and, for an agent, its trajectory.

The run folder is one of `run_agent.py` (an agent) or of `run_community_edit.py` (a scripted edit). An agent run is
written to `<out>/{inputs,edit,results,trajectory}`, and the community maps it was given to
`data/community-maps/<name>/`, where runs share them; a published maps folder never changes, so maps with other contents
need a folder of another name. A scripted edit gets `<out>/{inputs,edit,results}`.

Publishing fails, leaving nothing behind, if the edit spec does not rebuild the run's final edit bit for bit, if the
maps or the prompt differ from what the run recorded, if the harness code of `--commit` is not the code that ran, or if
a file to publish holds a key, a machine path, an e-mail address or the local user name. Local paths in the run's
settings are replaced by placeholders and the key file's path is left out. The run folder's README is written by hand
and never touched.

An agent's final edit is given with `--spec`: one or more files, applied together, each a spec (a list of pieces) or a
`screen` result holding its `stack_spec`. A scripted edit's spec is derived from the run's own record.

    uv run --no-sync python scripts/export_run.py --run-dir ~/wsp_runs/agent/run1 --spec ~/spec.json --commit HEAD \\
        --maps ~/wsp_data/communities/gemma-3-270m-it --out runs/my-agent-run
    uv run --no-sync python scripts/export_run.py --run-dir ~/wsp_runs/community_confirm/greedy9 \\
        --out runs/community-scaling
"""

import argparse
import getpass
import gzip
import hashlib
import json
import os
import shutil
import subprocess
import tempfile

from wsp import model as wsp_model
from wsp import shared_runs

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MAPS_PREFIX = "communities/"
PUBLISHED_MAPS = "data/community-maps"
PARTS = ("inputs", "edit", "results", "trajectory")  # a scripted edit has no trajectory


def load_json(path):
    with open(path) as file:
        return json.load(file)


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        file.write(text)


def write_json(path, value):
    write_text(path, json.dumps(value, indent=1) + "\n")


def write_gzip(source, target):
    """Compress `source` into `target` with no timestamp, so the same input gives the same bytes."""
    os.makedirs(os.path.dirname(target), exist_ok=True)
    with open(source, "rb") as input_file, open(target, "wb") as output_file:
        with gzip.GzipFile(filename="", fileobj=output_file, mode="wb", mtime=0) as compressed:
            shutil.copyfileobj(input_file, compressed)


def check_commit(commit, harness_hashes):
    """The full hash of `commit`, after checking that its harness files are the ones that ran."""
    full = subprocess.run(["git", "rev-parse", commit], cwd=ROOT, capture_output=True, text=True, check=True)
    different = []
    for name, digest in harness_hashes.items():
        shown = subprocess.run(["git", "show", f"{commit}:src/wsp/harness/{name}"], cwd=ROOT, capture_output=True)
        if shown.returncode or hashlib.sha256(shown.stdout).hexdigest() != digest:
            different.append(name)
    if different:
        raise SystemExit(f"{commit} is not the code that ran; harness files differ: {different}")
    return full.stdout.strip()


def public_arguments(arguments, run_dir, maps_name):
    """The run's command-line settings with local paths replaced and the key file left out."""
    public = {name: value for name, value in arguments.items() if name != "api_key_file"}
    public["run_dir"] = "<run-dir>"
    if public.get("community_maps"):
        public["community_maps"] = f"{PUBLISHED_MAPS}/{maps_name}"
    home = os.path.expanduser("~")
    for name, value in public.items():
        if isinstance(value, str):
            public[name] = value.replace(run_dir, "<run-dir>").replace(home, "~")
    return public


def check_maps(maps_dir, data_manifest):
    """The map files the run recorded, after checking that `maps_dir` holds exactly those bytes."""
    recorded = {name: digest for name, digest in data_manifest["files"].items() if name.startswith(MAPS_PREFIX)}
    different = [
        name
        for name, digest in recorded.items()
        if shared_runs.file_sha256(os.path.join(maps_dir, name[len(MAPS_PREFIX) :])) != digest
    ]
    if different:
        raise SystemExit(f"these maps are not the ones the agent saw: {different}")
    return [name[len(MAPS_PREFIX) :] for name in recorded]


def read_spec(paths):
    """The pieces of every spec file: a list of pieces, or a `screen` result with its `stack_spec`."""
    pieces = []
    for path in paths:
        content = load_json(os.path.expanduser(path))
        pieces += content["stack_spec"] if isinstance(content, dict) else content
    return pieces


def write_edit(spec, inner, staging):
    """Publish the spec and the run's manifest, after checking that the spec rebuilds the final edit."""
    manifest = load_json(os.path.join(inner, "final", "manifest.json"))
    model_dir = wsp_model.ensure_model()
    mismatches = shared_runs.edit_mismatches(shared_runs.rebuild_edit(spec, model_dir), manifest, model_dir)
    if mismatches:
        raise SystemExit("the spec does not rebuild the run's final edit:\n" + "\n".join(mismatches))
    write_json(os.path.join(staging, "edit", "spec.json"), spec)
    write_json(os.path.join(staging, "edit", "manifest.json"), manifest)


def write_evaluation(inner, staging):
    os.makedirs(os.path.join(staging, "results"))
    shutil.copyfile(os.path.join(inner, "evaluation.json"), os.path.join(staging, "results", "evaluation.json"))


def export_scripted(run_dir, meta, staging):
    """A scripted edit: how it was made, its spec and its scores."""
    settings = {"n_problems": 0, "eval_dev": meta["args"]["eval_dev"], "eval_heldout": meta["args"]["eval_heldout"]}
    config = {
        "driver": meta["driver"],
        "started": meta["started"],
        "target_model": {"id": wsp_model.MODEL_ID, "revision": wsp_model.REVISION},
        "settings": settings,
        "source_sha256": {name: value for name, value in meta.items() if name.endswith("_sha256")},
        "data_version": meta["data_version"],
        "data_manifest": meta["data_manifest"],
    }
    write_json(os.path.join(staging, "inputs", "config.json"), config)
    inner = os.path.join(run_dir, "run")
    columns = meta["stack"]["factors"]
    entries = meta.get("deletions", {}).get("positions", {})
    # a record of deletions lists bare positions, which were set to +0.0
    deleted = {name: changes for name, changes in entries.items() if changes and not isinstance(changes[0], list)}
    scaled = {name: changes for name, changes in entries.items() if name not in deleted}
    spec = shared_runs.spec_from_factors(columns, scaled) if columns or scaled else []
    write_edit(spec + shared_runs.zeroing_spec(deleted), inner, staging)
    write_evaluation(inner, staging)


def export_agent(args, run_dir, meta, staging):
    """An agent run: what the agent was given, its final edit, its scores and what it did."""
    missing = [flag for flag in ("spec", "commit", "maps") if not getattr(args, flag)]
    if missing:
        raise SystemExit(f"an agent run needs --{', --'.join(missing)}")
    inner = os.path.join(run_dir, "run")
    with open(os.path.join(inner, "events.jsonl")) as file:
        events = [json.loads(line) for line in file]
    prompts = [event["text"] for event in events if event["type"] == "prompt"]
    results = [event for event in events if event["type"] == "result"]
    started = next(event for event in events if event["type"] == "init")

    # ----- inputs -----
    with open(os.path.join(run_dir, "first_prompt.txt"), encoding="utf-8") as file:
        first_prompt = file.read()
    if hashlib.sha256(first_prompt.encode()).hexdigest() != meta["prompt_sha256"]:
        raise SystemExit("first_prompt.txt is not the prompt the run recorded")
    write_text(os.path.join(staging, "inputs", "prompt.txt"), first_prompt)
    reminders = "\n\n".join(f"## Reminder {number}\n\n{text}" for number, text in enumerate(prompts[1:], start=1))
    write_text(os.path.join(staging, "inputs", "reminders.md"), reminders + "\n")
    data_manifest = load_json(os.path.join(run_dir, "data", "manifest.json"))
    write_json(os.path.join(staging, "inputs", "data_manifest.json"), data_manifest)
    maps_dir = os.path.abspath(os.path.expanduser(args.maps))
    maps_name = os.path.basename(maps_dir)
    map_files = check_maps(maps_dir, data_manifest)
    config = {
        "model": meta["args"]["model"],
        "effort": meta["args"]["effort"],
        "system_prompt": meta["system_prompt"],
        "claude_code_version": started.get("claude_code_version"),
        "settings": public_arguments(meta["args"], run_dir, maps_name),
        "target_model": {"id": wsp_model.MODEL_ID, "revision": wsp_model.REVISION},
        "code_commit": check_commit(args.commit, meta["harness_sha256"]),
        "harness_sha256": meta["harness_sha256"],
        "data_version": meta["data_version"],
        "data_manifest": meta["data_manifest"],
        "prompt_sha256": meta["prompt_sha256"],
        "started": meta["started"],
        "finished": meta["finished"],
        "session": meta["session"],
        "cost_estimate_usd": results[-1]["cost_estimate_usd"] if results else None,
    }
    write_json(os.path.join(staging, "inputs", "config.json"), config)

    # ----- final edit and scores -----
    write_edit(read_spec(args.spec), inner, staging)
    write_evaluation(inner, staging)
    for path in args.extra_result:
        extra = load_json(os.path.expanduser(path))
        if "run_dir" in extra:
            extra["run_dir"] = "<run-dir>"
        write_json(os.path.join(staging, "results", os.path.basename(path)), extra)

    # ----- trajectory -----
    trajectory = os.path.join(staging, "trajectory")
    os.makedirs(trajectory)
    shutil.copyfile(os.path.join(inner, "explanations.md"), os.path.join(trajectory, "explanations.md"))
    notes = os.path.join(inner, "work", "notes.md")
    if os.path.exists(notes):
        shutil.copyfile(notes, os.path.join(trajectory, "notes.md"))
    for name in ("events.jsonl", "tool_calls.jsonl"):
        write_gzip(os.path.join(inner, name), os.path.join(trajectory, name + ".gz"))

    # ----- community maps, shared between runs -----
    for name in map_files:
        target = os.path.join(staging, "maps", maps_name, name)
        os.makedirs(os.path.dirname(target), exist_ok=True)
        shutil.copyfile(os.path.join(maps_dir, name), target)
    return maps_name


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run-dir", required=True, help="a finished and evaluated run folder")
    parser.add_argument("--spec", nargs="+", help="agent runs: the files whose pieces make the final edit")
    parser.add_argument("--commit", help="agent runs: the commit whose harness code ran")
    parser.add_argument("--maps", help="agent runs: the community maps folder the run was given")
    parser.add_argument("--extra-result", nargs="*", default=[], help="further result files to publish")
    parser.add_argument("--out", required=True, help="the run's folder under runs/")
    args = parser.parse_args()
    out = os.path.abspath(args.out)
    existing = [part for part in PARTS if os.path.exists(os.path.join(out, part))]
    if existing:
        raise SystemExit(f"{out} already holds {existing}; remove them to export again")

    run_dir = os.path.abspath(os.path.expanduser(args.run_dir))
    meta = load_json(os.path.join(run_dir, "run_meta.json"))
    with tempfile.TemporaryDirectory() as staging:
        if "model" in meta["args"]:
            maps_name = export_agent(args, run_dir, meta, staging)
        else:
            maps_name = export_scripted(run_dir, meta, staging)
        private = shared_runs.private_files(staging, extra_words=[getpass.getuser()])
        if private:
            raise SystemExit("private text in files to publish:\n" + json.dumps(private, indent=1))
        if maps_name:
            maps_out = os.path.join(ROOT, PUBLISHED_MAPS, maps_name)
            shared_runs.publish_folder(os.path.join(staging, "maps", maps_name), maps_out)
            print(f"community maps: {maps_out}")
        for part in PARTS:
            if os.path.exists(os.path.join(staging, part)):
                shutil.copytree(os.path.join(staging, part), os.path.join(out, part))
    print(f"published {out}")


if __name__ == "__main__":
    main()
