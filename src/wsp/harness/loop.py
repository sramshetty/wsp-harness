"""The run loop: keeps the agent working until the forward-pass budget is spent and the final answer is given.

The inner cycle (model reply, tool call, tool result, repeat) belongs to the driver's SDK. This loop sits on top and is
provider-neutral: after each query it nudges an agent that stopped early (a limited number of times), continues after a
per-query turn cap, delivers pre-registered experimenter notices, optionally restarts the conversation with a handoff
(the agent's notes and its edit state), and finally asks for the final answer once the budget is spent."""

from __future__ import annotations

import os

from typing import TYPE_CHECKING
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext
    from wsp.harness.drivers.base import Driver

NUDGE = (
    "You still have {left} forward-pass(es) left and the session continues until they are used. Continue the "
    "work (call a tool), or if you are certain there is nothing more to learn, say so and make your final choice."
)
FINAL = (
    "All {budget} forward passes are used. Make your final choice now: the edits that edited() reports are "
    "submitted. Reply without calling a tool, saying what you changed, the evidence for it and why you expect it to "
    "help."
)


def handoff_message(task_prompt: str, context: RunContext) -> str:
    """The first prompt of a fresh conversation after a handoff: the task, the agent's notebook and its edit state."""
    notes_path = os.path.join(context.dir, "work", "notes.md")
    notes = open(notes_path).read()[-12000:] if os.path.exists(notes_path) else "(no notes yet)"
    return (
        task_prompt
        + "\n\nTHIS IS A CONTINUATION: the conversation was restarted. Your notebook (/work/notes.md) follows, then "
        "the state of your work.\n--- notes.md ---\n"
        + notes
        + f"\n--- state ---\nPasses used: {context.ledger.used}/{context.state['budget']}. Edited tensors now: "
        f"{context.store.edited()}. Continue from here."
    )


async def run_loop(
    context: RunContext,
    driver: Driver,
    first_prompt: str,
    *,
    nudge_limit: int = 3,
    handoff_after: int | None = None,
    max_total_turns: int = 400,
    notices: dict[int, str] | None = None,
) -> Json:
    """Drive the conversation until the budget is spent and the final answer is given.

    Args:
        context: the RunContext (ledger, state, logging).
        driver: the Driver for the model provider.
        first_prompt: the task prompt.
        nudge_limit: how many times an agent that stops without a tool call is sent back to work.
        handoff_after: restart the conversation (with notes and edit state) every this many assistant turns, or never.
        max_total_turns: stop after this many assistant turns in all.
        notices: {assistant_turn_number: text}, experimenter messages added to the next prompt once (pre-registered,
            logged).

    Returns:
        A summary dict: sessions, assistant_turns, nudges and why the run ended.
    """
    notices = dict(notices or {})
    n_turns = n_nudges = sessions = 0
    final_done = False
    prompt = first_prompt
    summary: Json = {"sessions": 0, "assistant_turns": 0, "nudges": 0, "ended": None}
    while True:
        sessions += 1
        await driver.open()
        try:
            outcome = await driver.query(prompt)
            n_turns += outcome.turns
            while True:
                turns_here = n_turns
                used_tool = outcome.used_tool or outcome.capped  # a capped query ran out of turns, not of work
                if outcome.failure:
                    summary["ended"] = outcome.failure
                    final_done = True
                if final_done:
                    break
                if context.ledger.remaining <= 0:
                    final_done = True
                    final = await driver.query(FINAL.format(budget=context.state["budget"]))
                    n_turns += final.turns
                    summary["ended"] = "final_answer"
                    break
                if not used_tool:
                    n_nudges += 1
                    if n_nudges > nudge_limit:
                        summary["ended"] = "nudge_limit"
                        final_done = True
                        break
                    next_prompt = NUDGE.format(left=context.ledger.remaining)
                else:
                    next_prompt = "Continue."
                note = [text for turn, text in sorted(notices.items()) if turn <= n_turns]
                for turn in [turn for turn in notices if turn <= n_turns]:
                    del notices[turn]
                    context.log("notice", at_turn=turn)
                if note:
                    next_prompt = "NOTE FROM THE EXPERIMENTERS: " + " ".join(note) + "\n\n" + next_prompt
                if n_turns >= max_total_turns:
                    summary["ended"] = "max_total_turns"
                    final_done = True
                    break
                if handoff_after and turns_here >= handoff_after * sessions:
                    prompt = (
                        ("NOTE FROM THE EXPERIMENTERS: " + " ".join(note) + "\n\n") if note else ""
                    ) + handoff_message(first_prompt, context)
                    break  # leave this conversation: a fresh one starts with the handoff
                outcome = await driver.query(next_prompt)
                n_turns += outcome.turns
        finally:
            await driver.close()
        if final_done:
            break
    summary.update(sessions=sessions, assistant_turns=n_turns, nudges=n_nudges)
    return summary
