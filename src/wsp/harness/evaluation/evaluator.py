"""Agent-blind evaluation of a finished run: the final edit is applied to a copy of the model and scored, PAIRED against
the unedited model on the SAME backend and batch
layout (so the noise floor is exactly zero), on the splits the agent never saw. Also checks that the applied weights
match the exported manifest (hash of every edited
tensor) and builds the winner's-curse table (the agent's own dev measurements vs the evaluator's dev and held-out
numbers).

Besides the dev package and the held-out split it scores the two transfer splits (word templates the agent never saw,
and operand sizes outside the practice range) and the edit's collateral damage on text that is not arithmetic
(`collateral.collateral_damage`).
"""

from __future__ import annotations

import glob
import json
import os

import numpy as np

from wsp.harness.kernel.runtime import stnp

from typing import TYPE_CHECKING
from collections.abc import Sequence
from wsp.types import Item, Json

if TYPE_CHECKING:
    from wsp.harness.service.hf import HFService


class FinalEdit:
    """The exported final edit, with the interface HFService.sync expects (`edited()` and `edits`)."""

    def __init__(self, run_dir: str) -> None:
        final_dir = os.path.join(run_dir, "final")
        self.manifest = json.load(open(os.path.join(final_dir, "manifest.json")))
        archive = np.load(os.path.join(final_dir, "edit.npz"))
        self.edits = {tensor["name"]: stnp.bits_to_f32(archive[tensor["key"]]) for tensor in self.manifest["tensors"]}

    def edited(self) -> list[str]:
        """Names of the edited tensors, sorted."""
        return sorted(self.edits)


def verify_applied(service: HFService, final: FinalEdit) -> list[str]:
    """Every edited parameter of the service's edit copy hashes to the manifest's `edited_sha256` (the edit was applied
    exactly)."""
    params = dict(service.edit.named_parameters())
    bad = []
    for tensor in final.manifest["tensors"]:
        applied_hash = stnp.sha256_bits(stnp.bf16_bits(params[tensor["name"]].detach().float().cpu().numpy()))
        if applied_hash != tensor["edited_sha256"]:
            bad.append(tensor["name"])
    return bad


def _paired(original_scores: Sequence[float], edited_scores: Sequence[float]) -> Json:
    differences = np.asarray(edited_scores, float) - np.asarray(original_scores, float)
    n_items = len(differences)
    return {
        "n": n_items,
        "orig": float(np.mean(original_scores)),
        "edited": float(np.mean(edited_scores)),
        "diff": float(differences.mean()),
        "se": float(differences.std(ddof=1) / np.sqrt(n_items)) if n_items > 1 else None,
        "up": int((differences > 0).sum()),
        "down": int((differences < 0).sum()),
    }


def evaluate_split(service: HFService, items: list[Item], *, mode: str = "prefill", max_tokens: int = 64) -> Json:
    """Paired original-vs-edited exact match and answer log-prob on `items`, overall and per operation.

    Args:
        service: forward-pass service holding both models.
        items: problems to score.
        mode: scoring mode.
        max_tokens: generation limit.
    """
    from wsp.synth import score as synth_score

    result_original, result_edited = (
        service._generate_one("original", items, max_tokens),
        service._generate_one("edited", items, max_tokens),
    )
    ex_o, ex_e = [record["correct"] for record in result_original], [record["correct"] for record in result_edited]
    lp_o = [
        record["answer_logprob"]
        for record in synth_score.teacher_forced(service.orig, service.tok, items, mode=mode, log=lambda *_: None)
    ]
    lp_e = [
        record["answer_logprob"]
        for record in synth_score.teacher_forced(service.edit, service.tok, items, mode=mode, log=lambda *_: None)
    ]
    unstopped = {
        name: sum(record["finish_reason"] == "length" for record in records)
        for name, records in (("orig", result_original), ("edited", result_edited))
    }
    result = {
        "exact": _paired(ex_o, ex_e),
        "answer_logprob": _paired(lp_o, lp_e),
        "unstopped": unstopped,
        "by_op": {},
        "by_format": {},
    }
    for table, field in (("by_op", "op"), ("by_format", "format")):
        for value in sorted({i[field] for i in items}):
            indices = [k for k, i in enumerate(items) if i[field] == value]
            result[table][value] = {
                "exact": _paired([ex_o[k] for k in indices], [ex_e[k] for k in indices]),
                "answer_logprob": _paired([lp_o[k] for k in indices], [lp_e[k] for k in indices]),
            }
    return result


def standard_splits(
    dev_items: list[Item], *, eval_dev: int = 1000, eval_heldout: int = -1, transfer: bool = True, version: str = "v1"
) -> dict[str, list[Item]]:
    """The splits every finished run is scored on.

    Args:
        dev_items: the practice problems the run had.
        eval_dev: how many of them to score (a stratified subset).
        eval_heldout: held-out problems to score (-1 = all of them).
        transfer: also score the two transfer splits, whole (unseen word templates; out-of-range operand sizes).
        version: frozen data version.
    """
    from wsp.harness.setup import datapkg
    from wsp.synth import data as synth_data

    splits = {
        "dev_package": datapkg.stratified(dev_items, eval_dev, seed=0),
        "heldout": datapkg.stratified(
            synth_data.load(version, "heldout"), None if eval_heldout < 0 else eval_heldout, seed=0
        ),
    }
    if transfer:
        splits["transfer_t1"] = synth_data.load(version, "transfer_t1")
        splits["transfer_t2"] = synth_data.load(version, "transfer_t2")
    return splits


def agent_measurements(run_dir: str) -> list[Json]:
    """The paired differences the agent itself saw (from the saved forward-pass results), in order."""
    rows = []
    for file_path in sorted(
        glob.glob(os.path.join(run_dir, "requests", "fwd_*.done.json")),
        key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]),
    ):
        measurement = json.load(open(file_path))
        if measurement.get("type") == "generate" and "paired" in measurement:
            rows.append(
                {
                    "k": int(os.path.basename(file_path).split("_")[1].split(".")[0]),
                    "items": measurement["paired"]["items"],
                    "diff": measurement["paired"]["accuracy_difference"],
                    "se": measurement["paired"]["standard_error"],
                }
            )
    return rows


def evaluate_run(
    run_dir: str,
    service: HFService,
    splits: dict[str, list[Item]],
    *,
    mode: str = "prefill",
    max_tokens: int = 64,
    collateral: bool = True,
) -> Json:
    """splits: {name: items}. Writes run_dir/evaluation.json and returns it.

    Args:
        run_dir: a finished run's directory.
        service: forward-pass service to apply the final edit to.
        splits: split name to items.
        mode: scoring mode.
        max_tokens: generation limit.
        collateral: also measure the edit's effect on non-arithmetic text.
    """
    final = FinalEdit(run_dir)
    service.sync(final)
    bad = verify_applied(service, final)
    result = {
        "edit_state_hash": final.manifest["state_hash"],
        "edited_tensors": [tensor["name"] for tensor in final.manifest["tensors"]],
        "applied_hash_mismatches": bad,
        "splits": {},
    }
    if bad:
        raise RuntimeError(f"the edit was not applied exactly: {bad}")
    for name, items in splits.items():
        result["splits"][name] = evaluate_split(service, items, mode=mode, max_tokens=max_tokens)
    if collateral:
        from wsp.harness.evaluation.collateral import collateral_damage

        result["collateral"] = collateral_damage(service)
    seen = agent_measurements(run_dir)
    best = max(seen, key=lambda r: r["diff"]) if seen else None
    ledger = json.load(open(os.path.join(run_dir, "ledger.json")))
    result["winners_curse"] = {
        "agent_measurements": seen,
        "agent_best_paired_gain": best,
        "candidates_screened_passes": ledger["used"],
        **{f"{split_name}_gain": result["splits"][split_name]["exact"]["diff"] for split_name in result["splits"]},
    }
    json.dump(result, open(os.path.join(run_dir, "evaluation.json"), "w"), indent=1)
    return result
