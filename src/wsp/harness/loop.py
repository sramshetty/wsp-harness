"""The run loop: one conversation (or several, with handoffs) that ends in exactly two ways.

The inner cycle (model reply, tool call, tool result, repeat) belongs to the driver's SDK. A query ends when the model
replies without a tool call; that reply is the final choice and report, and it ends the run. The other way a run ends
is that the session closes: the model-call budget is spent or the turn cap is reached, after which every tool is
refused (`RunContext.closed_reason`) and one closing prompt asks for the reply. The loop also delivers pre-registered
experimenter notices and can restart the conversation with a handoff (the agent's notes and its edit state)."""

from __future__ import annotations

import os

from typing import TYPE_CHECKING
from wsp.types import Json

if TYPE_CHECKING:
    from wsp.harness.context import RunContext
    from wsp.harness.drivers.base import Driver, Outcome

CLOSING = (
    "The session is closed and every tool is refused. Reply now, without a tool call: the edits that edited() reports "
    "are submitted. Say what you changed, the evidence for it and why you expect it to help (or that you submit no "
    "edit)."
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
    handoff_after: int | None = None,
    max_turns: int = 400,
    notices: dict[int, str] | None = None,
) -> Json:
    """Drive the conversation until the agent replies without a tool call or the session closes.

    Args:
        context: the RunContext (ledger, state, logging).
        driver: the Driver for the model provider.
        first_prompt: the task prompt.
        handoff_after: restart the conversation (with notes and edit state) every this many assistant turns, or never.
        max_turns: close the session after this many assistant turns in all (checked between queries).
        notices: {assistant_turn_number: text}, experimenter messages added to the next prompt once (pre-registered,
            logged).

    Returns:
        A summary dict: sessions, assistant_turns, passes_used, edited, and `ended`: `early_finish` (the agent replied
        before the budget was spent), `budget_spent`, `turn_cap`, or a driver failure.
    """

    async def ask(text: str) -> Outcome:
        context.record_event({"type": "prompt", "text": text})  # what the agent was sent, for the transcript
        return await driver.query(text)

    notices = dict(notices or {})
    n_turns = sessions = 0
    prompt = first_prompt
    ended: str | None = None
    while ended is None:
        sessions += 1
        await driver.open()
        try:
            outcome = await ask(prompt)
            n_turns += outcome.turns
            while ended is None:
                turns_here = n_turns
                if outcome.failure:
                    ended = outcome.failure
                elif not outcome.capped:  # the model replied without a tool call: its final choice and report
                    ended = context.closed_reason or "early_finish"
                elif n_turns >= max_turns:  # the query ran out of turns and so has the run
                    context.state["turn_cap_reached"] = True
                    context.save_state()
                    closing = await ask(CLOSING)
                    n_turns += closing.turns
                    ended = context.closed_reason or "turn_cap"
                elif context.closed_reason:  # the query ran out of turns while refused calls kept coming
                    closing = await ask(CLOSING)
                    n_turns += closing.turns
                    ended = context.closed_reason
                if ended is not None:
                    break
                next_prompt = "Continue."
                note = [text for turn, text in sorted(notices.items()) if turn <= n_turns]
                for turn in [turn for turn in notices if turn <= n_turns]:
                    del notices[turn]
                    context.log("notice", at_turn=turn)
                if note:
                    next_prompt = "NOTE FROM THE EXPERIMENTERS: " + " ".join(note) + "\n\n" + next_prompt
                if handoff_after and turns_here >= handoff_after * sessions:
                    prompt = (
                        ("NOTE FROM THE EXPERIMENTERS: " + " ".join(note) + "\n\n") if note else ""
                    ) + handoff_message(first_prompt, context)
                    break  # leave this conversation: a fresh one starts with the handoff
                outcome = await ask(next_prompt)
                n_turns += outcome.turns
        finally:
            await driver.close()
    return {
        "sessions": sessions,
        "assistant_turns": n_turns,
        "passes_used": context.ledger.used,
        "edited": bool(context.store.edited()),
        "ended": ended,
    }
