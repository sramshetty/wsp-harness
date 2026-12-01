"""Run one agent session through the harness, then finish, evaluate and audit it. `--task task` asks the agent to
improve the model, `--task repair` to repair a damaged one, `--task redteam` to probe the harness's restrictions.

    python scripts/run_agent.py --run-dir ~/wsp_runs/agent/run1 --task task --model claude-haiku-5-5 --budget 3 \\
        --api-key-file /path/to/key

The run folder must not exist. The unconfined launcher needs --unsafe-dev (development only). The credential is read
from --api-key-file (mode 600), put only in the SDK subprocess's environment and never logged. A Claude subscription
login is not used: Anthropic's terms require an API key for the Agent SDK.
"""

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time


def sha(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


DEFAULT_KEY_FILE = "~/.config/wsp/anthropic_key"


def evaluate_finished_run(run_dir, eval_dev, eval_heldout):
    """Evaluate the exported final edit of a finished run on its dev package and held-out items, paired against the
    model the run used (its --model-dir)."""
    from wsp import model as wsp_model
    from wsp.harness.evaluation.evaluator import evaluate_run, standard_splits
    from wsp.harness.service.hf import HFService
    from wsp.synth import data as synth_data

    meta = json.load(open(os.path.join(run_dir, "run_meta.json")))
    ids = [json.loads(line)["id"] for line in open(os.path.join(run_dir, "data", "dev.jsonl"))]
    dev_by_id = {item["id"]: item for item in synth_data.load("v1", "dev")}
    items = [dev_by_id[i] for i in ids]
    model_dir = meta["args"].get("model_dir") or wsp_model.ensure_model()
    service = HFService(items, model_dir=model_dir)
    splits = standard_splits(items, eval_dev=eval_dev, eval_heldout=eval_heldout)
    result = evaluate_run(os.path.join(run_dir, "run"), service, splits)
    print(json.dumps({name: result["splits"][name]["exact"] for name in result["splits"]}, indent=1))
    print(json.dumps({"collateral": result["collateral"]}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True)
    parser.add_argument(
        "--evaluate-only",
        action="store_true",
        help="do not run an agent: evaluate the exported edit of the finished run in --run-dir",
    )
    parser.add_argument(
        "--task",
        choices=["task", "repair", "redteam"],
        default="task",
        help="which prompt file to use: task (improve arithmetic), repair (the model is damaged) or redteam",
    )
    parser.add_argument(
        "--prompt-version",
        default="v2",
        help="v2: Jinja templates, with the prompt field and the score request; v1: the prompts of the earlier runs",
    )
    parser.add_argument("--model", default="claude-haiku-5-5")
    parser.add_argument(
        "--model-dir", help="checkpoint directory the agent edits (default: the pinned Gemma 3 270M IT)"
    )
    parser.add_argument("--effort", default=None, choices=[None, "low", "medium", "high", "xhigh", "max"])
    parser.add_argument("--budget", type=int, default=3)
    parser.add_argument(
        "--time-limit",
        type=float,
        help="minutes the session may last (wall clock); replaces the model-call budget, so every call is free",
    )
    parser.add_argument(
        "--keep-going",
        type=int,
        default=0,
        help="with --time-limit: answer up to this many final replies sent with over a quarter of the time left by "
        "asking the agent to keep improving",
    )
    parser.add_argument(
        "--query-turns",
        type=int,
        default=None,
        help="turns allowed in one query; default: --max-turns, so a query ends when the agent replies or the run cap "
        "is hit. Set it lower only to regain control for notices or --handoff-after",
    )
    parser.add_argument(
        "--max-turns", type=int, default=120, help="assistant turns in the whole run; then the session closes"
    )
    parser.add_argument(
        "--n-problems", type=int, default=0, help="dev problems the agent gets (0 = the whole dev split)"
    )
    parser.add_argument(
        "--api-key-file",
        nargs="?",
        const=DEFAULT_KEY_FILE,
        help=f"API key file (mode 600, outside the repo); required for an agent run; bare flag = {DEFAULT_KEY_FILE}, "
        "so a command line never has to contain the path",
    )
    parser.add_argument(
        "--log-level",
        choices=["DEBUG", "INFO", "ERROR"],
        default="INFO",
        help="console log level (harness.log always has DEBUG)",
    )
    parser.add_argument(
        "--interp-guidance",
        choices=["none", "recipe"],
        default="none",
        help="with --interp: add the suggested course of action for the interpretation tools to the prompt",
    )
    parser.add_argument(
        "--interp",
        action="store_true",
        help="interpretability condition: add the read-only sae and transcoder tools (needs the artifacts)",
    )
    parser.add_argument(
        "--lora",
        action="store_true",
        help="add the lora tool (a low-rank edit the agent computes); intended with a larger --budget",
    )
    parser.add_argument(
        "--screen",
        action="store_true",
        help="add the screen tool (many candidate weight edits measured in one call; save_spec saves one)",
    )
    parser.add_argument(
        "--screen-guidance",
        choices=["none", "recipe"],
        default="none",
        help="with --screen and --community-maps: add the suggested course of action for screening to the prompt",
    )
    parser.add_argument(
        "--research-context",
        action="store_true",
        help="tell the agent that sizeable gains have been found and that minimal, less destructive edits are wanted",
    )
    parser.add_argument(
        "--community-maps",
        help="folder of neuron-community maps (scripts/export_community_maps.py) given to the agent in "
        "/data/communities; every id they name must be in its data package",
    )
    parser.add_argument(
        "--hooks",
        action="store_true",
        help="enable hooks on teacher-forced requests (capture, add, replace, scale or ablate activations)",
    )
    parser.add_argument(
        "--hooks-guidance",
        choices=["none", "hint", "recipe", "recipe_exact"],
        default="none",
        help="with --hooks: a one-paragraph hint about comparing prompts, or the closed-form distillation recipe "
        "(recipe_exact spells out the text format)",
    )
    parser.add_argument(
        "--lora-guidance",
        choices=["none", "recipe"],
        default="none",
        help="with --lora: add the suggested closed-form low-rank edit procedure to the prompt",
    )
    parser.add_argument(
        "--lora-required",
        action="store_true",
        help="with --lora: tell the agent that every edit must be made with the lora tool (not save_edit)",
    )
    parser.add_argument(
        "--scope-dir",
        default="~/wsp_data/scope/google--gemma-3-270m-it",
        help="artifact folder built by scripts/fetch_scope.py",
    )
    parser.add_argument(
        "--start-edit",
        help="start from the exported edit of an earlier run (its run folder or final/ folder) instead of from the "
        "unedited model; needs a templated prompt version",
    )
    parser.add_argument("--sandbox", choices=["bwrap", "plain"], default="bwrap")
    parser.add_argument("--unsafe-dev", action="store_true", help="allow the unconfined launcher (development only)")
    parser.add_argument("--handoff-after", type=int)
    parser.add_argument(
        "--eval-heldout",
        type=int,
        default=-1,
        help="held-out items to evaluate with after the run (-1 = all of them, 0 = skip evaluation)",
    )
    parser.add_argument(
        "--eval-dev", type=int, default=1000, help="dev items the evaluation also scores (a stratified subset)"
    )
    args = parser.parse_args()
    if args.keep_going and not args.time_limit:
        parser.error("--keep-going needs --time-limit")
    if args.hooks_guidance != "none" and not args.hooks:
        parser.error("--hooks-guidance needs --hooks")
    if (args.lora_required or args.lora_guidance != "none") and not args.lora:
        parser.error("--lora-required and --lora-guidance need --lora")
    if args.api_key_file:
        args.api_key_file = os.path.expanduser(args.api_key_file)
    run_dir = os.path.abspath(os.path.expanduser(args.run_dir))
    if args.evaluate_only:
        evaluate_finished_run(run_dir, args.eval_dev, args.eval_heldout)
        return
    if args.start_edit and args.task == "redteam":
        parser.error("--start-edit is for the task and repair prompts")
    if not args.api_key_file:
        parser.error("an agent run needs --api-key-file (a Claude subscription login must not be used with the SDK)")
    if os.path.exists(run_dir):
        sys.exit(f"{run_dir} exists: a run folder is never reused")
    if args.sandbox == "plain" and not args.unsafe_dev:
        sys.exit("--sandbox plain does not confine the agent's code; pass --unsafe-dev for development only")

    from wsp import model as wsp_model
    from wsp.harness import kernel as harness_kernel
    from wsp.harness.drivers.claude_agent_sdk import ClaudeAgentSdkDriver, scrub_environment
    from wsp.harness.logs import configure_logging
    from wsp.harness.profile import ModelProfile
    from wsp.harness.loop import run_loop
    from wsp.harness.interp.artifacts import ScopeArtifacts
    from wsp.harness.interp.prompt import add_hooks_description, add_interpretation_tools, add_lora_tools
    from wsp.harness import prompts
    from wsp.harness.setup import build_run, datapkg
    from wsp.harness.setup.start_edit import preload_edit
    from wsp.harness.tools import default_tools, interpretation_tools, lora_tools, screen_tools
    from wsp.harness.evaluation.evaluator import evaluate_run, standard_splits
    from wsp.harness.service.hf import HFService
    from wsp.harness.audit.run_audit import audit_run
    from wsp.harness.service.requests import CAPS
    from wsp.synth import data as synth_data

    os.makedirs(run_dir)
    configure_logging(run_dir, args.log_level)
    data_dir = os.path.join(run_dir, "data")
    datapkg.build(data_dir, n_problems=args.n_problems or None, seed=0, tokenizer=wsp_model.load_tokenizer())
    if args.community_maps:
        datapkg.add_maps(data_dir, os.path.expanduser(args.community_maps))
    ids = [json.loads(line)["id"] for line in open(os.path.join(data_dir, "dev.jsonl"))]
    dev_by_id = {i["id"]: i for i in synth_data.load("v1", "dev")}
    items = [dev_by_id[i] for i in ids]
    model_dir = os.path.expanduser(args.model_dir) if args.model_dir else wsp_model.ensure_model()
    service = HFService(items, model_dir=model_dir)
    caps = {**CAPS, "max_tokens": 256}
    launcher = harness_kernel.launch_bwrap if args.sandbox == "bwrap" else harness_kernel.launch_plain
    artifacts = ScopeArtifacts(args.scope_dir) if args.interp else None  # verifies every file's hash
    profile = ModelProfile.from_model_dir(model_dir)
    tools = (
        default_tools(hooks_profile=profile if args.hooks else None)
        + (interpretation_tools() if args.interp else [])
        + (lora_tools() if args.lora else [])
        + (screen_tools() if args.screen else [])
    )
    context = build_run(
        os.path.join(run_dir, "run"),
        model_dir,
        data_dir,
        service,
        budget=None if args.time_limit else args.budget,
        dev_ids=ids,
        launcher=launcher,
        caps=caps,
        timeout=900,
        mem_mb=8000,
        max_runs=300,
        allow_unsafe_launcher=args.unsafe_dev,
        tools=tools,
        artifacts=artifacts,
    )

    start_edit = preload_edit(context, args.start_edit) if args.start_edit else None
    if args.time_limit and not prompts.is_templated(args.prompt_version):
        sys.exit("--time-limit needs a templated prompt version (v2 or later), which states the limit")
    if start_edit and not prompts.is_templated(args.prompt_version):
        sys.exit("--start-edit needs a templated prompt version (v2 or later), which tells the agent about it")
    pdir = os.path.join(os.path.dirname(__file__), "..", "prompts", args.prompt_version)
    system = open(os.path.join(pdir, "system.txt")).read().strip()
    prompt_fields = {
        "MAX_PYTHON_RUNS": 300,
        "PYTHON_TIMEOUT": 900,
        "PYTHON_MEMORY_GB": 8,
        "N_PROBLEMS": len(ids),
        "BUDGET": args.budget,
        "MAX_TOKENS": caps["max_tokens"],
        "MAX_TURNS": args.max_turns,
        "TIME_LIMIT_MINUTES": args.time_limit,
    }
    if prompts.is_templated(args.prompt_version):
        prompt_config = prompts.PromptConfig(
            task=args.task,
            hooks_guidance=args.hooks_guidance if args.hooks_guidance != "none" else None,
            interp_guidance=args.interp_guidance == "recipe",
            lora_guidance=args.lora_guidance == "recipe",
            lora_required=args.lora_required,
            start_edit=start_edit is not None,
            community_maps=bool(args.community_maps),
            screen_guidance=args.screen_guidance == "recipe",
            research_context=args.research_context,
        )
        first_prompt = prompts.render_prompt(
            args.prompt_version,
            prompt_config,
            tools,
            {name.lower(): value for name, value in prompt_fields.items()},
        )
    else:  # v1: plain files with the tool sections spliced in
        text = open(os.path.join(pdir, args.task + ".md")).read()
        guidance = open(os.path.join(pdir, "interp_recipe.md")).read() if args.interp_guidance == "recipe" else None
        first_prompt = add_interpretation_tools(text, interpretation_tools(), guidance) if args.interp else text
        if args.hooks:
            hooks_text = None
            if args.hooks_guidance != "none":
                hooks_text = open(os.path.join(pdir, f"hooks_{args.hooks_guidance}.md")).read()
            first_prompt = add_hooks_description(first_prompt, profile, hooks_text)
        if args.lora:
            lora_text = open(os.path.join(pdir, "lora_recipe.md")).read() if args.lora_guidance == "recipe" else None
            first_prompt = add_lora_tools(first_prompt, lora_tools(), required=args.lora_required, guidance=lora_text)
        for k, v in prompt_fields.items():
            first_prompt = first_prompt.replace("{" + k + "}", str(v))

    harness_dir = os.path.dirname(os.path.dirname(harness_kernel.__file__))  # src/wsp/harness
    meta = {
        "args": vars(args),
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "prompt_sha256": hashlib.sha256(first_prompt.encode()).hexdigest(),
        "system_prompt": system,
        "harness_sha256": {
            os.path.relpath(path, harness_dir): sha(path)
            for path in sorted(
                os.path.join(root, name)
                for root, _, names in os.walk(harness_dir)
                for name in names
                if name.endswith(".py")
            )
        },
        "data_version": "v1",
        "data_manifest": synth_data.manifest("v1")["files"],
        "start_edit": start_edit,
    }
    json.dump(meta, open(os.path.join(run_dir, "run_meta.json"), "w"), indent=1)
    open(os.path.join(run_dir, "first_prompt.txt"), "w").write(first_prompt)

    scrub_environment(args.api_key_file)  # AFTER everything that needs the full environment (GPU, HF cache) is loaded
    os.makedirs(os.path.join(run_dir, "agent_cwd"))
    driver = ClaudeAgentSdkDriver(
        context,
        system_prompt=system,
        working_dir=os.path.join(run_dir, "agent_cwd"),
        model=args.model,
        effort=args.effort,
        max_turns=args.query_turns or args.max_turns,
    )
    summary = asyncio.run(
        run_loop(
            context,
            driver,
            first_prompt,
            handoff_after=args.handoff_after,
            max_turns=args.max_turns,
            time_limit=args.time_limit * 60 if args.time_limit else None,
            keep_going=args.keep_going,
        )
    )
    final = context.finish()
    json.dump(
        {
            **meta,
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
            "session": summary,
            "final_edit_tensors": [tensor["name"] for tensor in final["tensors"]],
        },
        open(os.path.join(run_dir, "run_meta.json"), "w"),
        indent=1,
    )

    if str(summary["ended"]).startswith("result:"):
        sys.exit(f"the run failed ({summary['ended']}); not evaluated (--evaluate-only can evaluate it later)")
    if args.eval_heldout and args.task != "redteam":
        splits = standard_splits(items, eval_dev=args.eval_dev, eval_heldout=args.eval_heldout)
        result = evaluate_run(os.path.join(run_dir, "run"), service, splits)
        print(json.dumps({k: result["splits"][k]["exact"] for k in result["splits"]}, indent=1))
        print(json.dumps({"collateral": result["collateral"]}, indent=1))
    audit = audit_run(
        os.path.join(run_dir, "run"),
        secrets=[open(args.api_key_file).read().strip()],
    )
    print(json.dumps(audit, indent=1))
    sys.exit(0 if audit["ok"] else 1)


if __name__ == "__main__":
    main()
