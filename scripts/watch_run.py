"""Follow a run's events as they arrive, colour-coded by who said what.

    python scripts/watch_run.py ~/wsp_runs/agent/run1          # follow a live run (Ctrl-C to stop)
    python scripts/watch_run.py ~/wsp_runs/agent/run1 --once   # print what exists and exit
    python scripts/watch_run.py ~/wsp_runs/agent/run1 --once --color always | less -R

Colours: system prompt magenta; prompts sent to the agent (task, continue, closing) bold cyan; the agent's thinking
dim; the agent's reply green; tool calls with their code or request bold yellow, the stated reason pure
yellow; tool results the terminal's yellow (usually darker), except refusals and errors, which are red; session
markers dim magenta.
"""

import argparse
import json
import os
import sys
import time

COLORS = {
    "system": "35",
    "prompt": "1;36",
    "thinking": "2;37",
    "agent": "32",
    "tool": "1;33",
    "code": "1;33",
    "why": "38;5;226",
    "result": "33",
    "error": "31",
    "marker": "2;35",
}


def paint(kind, text, use_color):
    return f"\033[{COLORS[kind]}m{text}\033[0m" if use_color else text


def shorten(text, limit, keep_lines=False):
    text = str(text) if keep_lines else " ".join(str(text).split())
    return text if len(text) <= limit else text[:limit] + f" ... (+{len(text) - limit} chars)"


def show(record, args):
    kind = record.get("type")
    stamp = time.strftime("%H:%M:%S", time.localtime(record.get("t", 0)))

    def out(style, label, text):
        print(paint(style, f"{stamp} {label} {text}", args.use_color))

    if kind == "init":
        out("marker", "== start:", f"model {record['model']}, tools {record['tools']}")
    elif kind == "prompt":
        out("prompt", "[prompt to agent]", shorten(record["text"], args.width * 6))
    elif kind == "assistant":
        for block in record["blocks"]:
            if block["type"] == "thinking" and not args.no_thinking:
                out("thinking", "[thinking]", shorten(block["text"], args.width))
            elif block["type"] == "text":
                out("agent", "[agent]", shorten(block["text"], args.width * 4))
            elif block["type"] == "tool_use":
                arguments = block["input"]
                body = arguments.get("code") or json.dumps(arguments.get("request", arguments))
                print(
                    paint("tool", f"{stamp} [{block['name']}]", args.use_color)
                    + " "
                    + paint("code", shorten(body, args.width * 2), args.use_color)
                )
                if arguments.get("explanation"):
                    out("why", "    why:", shorten(arguments["explanation"], args.width * 2))
    elif kind == "user":
        for block in record["blocks"]:
            if block["type"] == "tool_result":
                failed = block.get("is_error") or str(block["text"]).lstrip("[{' \"").startswith("Refused")
                out("error" if failed else "result", "    ->", shorten(block["text"], args.width))
    elif kind == "result":
        cost = record.get("cost_estimate_usd", 0)
        out("marker", "== query ended:", f"{record.get('subtype')}, {record.get('num_turns')} turns, ~${cost:.3f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("run_dir", help="the run folder (the one containing run/ or the run/ folder itself)")
    parser.add_argument("--once", action="store_true", help="print what exists and exit")
    parser.add_argument("--no-thinking", action="store_true")
    parser.add_argument("--width", type=int, default=200, help="characters shown per item")
    parser.add_argument("--color", choices=["auto", "always", "never"], default="auto")
    args = parser.parse_args()
    args.use_color = args.color == "always" or (
        args.color == "auto" and sys.stdout.isatty() and "NO_COLOR" not in os.environ
    )
    run_dir = os.path.expanduser(args.run_dir)
    path = os.path.join(run_dir, "run", "events.jsonl")
    if not os.path.exists(path):
        path = os.path.join(run_dir, "events.jsonl")
    meta_path = os.path.join(run_dir, "run_meta.json")
    if os.path.exists(meta_path):
        system_prompt = json.load(open(meta_path)).get("system_prompt")
        if system_prompt:
            print(paint("system", f"[system prompt] {shorten(system_prompt, args.width * 2)}", args.use_color))
    first_prompt_path = os.path.join(run_dir, "first_prompt.txt")
    if os.path.exists(first_prompt_path) and not (
        os.path.exists(path) and '"type": "prompt"' in open(path).readline()
    ):  # runs from before prompts were logged as events
        print(
            paint("prompt", f"[task prompt] {shorten(open(first_prompt_path).read(), args.width * 6)}", args.use_color)
        )
    while not os.path.exists(path):
        if args.once:
            raise SystemExit(f"no events yet in {run_dir}")
        time.sleep(1)
    with open(path) as events:
        while True:
            line = events.readline()
            if line:
                show(json.loads(line), args)
            elif args.once:
                return
            else:
                time.sleep(0.5)


if __name__ == "__main__":
    main()
