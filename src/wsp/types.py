"""Shared type names for the loosely structured records that flow through the harness."""

from typing import Any

Json = dict[str, Any]  # a JSON-like record: a request, a service summary, a manifest, a log line
Item = dict[str, Any]  # a synthetic arithmetic item (see synth/gen.py for its fields)
