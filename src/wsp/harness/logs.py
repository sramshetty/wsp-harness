"""Operator logging for the harness: Python `logging` under the `wsp` logger, at INFO (what happens), DEBUG (details)
and ERROR (what went wrong, with tracebacks). Library code only calls `logging.getLogger(__name__)`; `configure_logging`
attaches the handlers, and the scripts call it once. The structured audit record (`tool_calls.jsonl`, `events.jsonl`)
is separate and always written."""

from __future__ import annotations

import logging
import os
import sys

LOG_FORMAT = "%(asctime)s %(levelname)-5s %(name)s: %(message)s"
LOG_FILE = "harness.log"
_FILE_LINES = 300  # a logged prompt or argument is cut at this many characters


def shorten(value: object, limit: int = _FILE_LINES) -> str:
    """One-line, length-limited text for a log message."""
    text = " ".join(str(value).split())
    return text if len(text) <= limit else text[:limit] + f"... (+{len(text) - limit} chars)"


def configure_logging(run_dir: str | None = None, console_level: str = "INFO") -> logging.Logger:
    """Send `wsp.*` logs to stderr at `console_level` and, if `run_dir` is given, everything (DEBUG) to its harness.log.

    Args:
        run_dir: the run folder that gets harness.log (created if missing), or None for console only.
        console_level: DEBUG, INFO or ERROR for the console.

    Returns:
        The `wsp` logger. Calling it again replaces the handlers it set before.
    """
    logger = logging.getLogger("wsp")
    for handler in list(logger.handlers):
        if getattr(handler, "_wsp_handler", False):
            logger.removeHandler(handler)
            handler.close()
    logger.setLevel(logging.DEBUG)
    logger.propagate = False
    formatter = logging.Formatter(LOG_FORMAT)
    console = logging.StreamHandler(sys.stderr)
    console.setLevel(console_level.upper())
    handlers: list[logging.Handler] = [console]
    if run_dir:
        os.makedirs(run_dir, exist_ok=True)
        handlers.append(logging.FileHandler(os.path.join(run_dir, LOG_FILE)))
    for handler in handlers:
        handler.setFormatter(formatter)
        handler._wsp_handler = True  # type: ignore[attr-defined]  # marks the handlers this function owns
        logger.addHandler(handler)
    return logger
