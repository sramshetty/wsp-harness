"""Turns the sandbox's edit proposals into edits. The kernel worker writes a proposed tensor under /work/.proposed and
asks the parent to store it; this is the parent's side. It derives the file from the tensor NAME and never reads a path
the sandbox sent, so the sandbox cannot point the parent at another file. A spec (`save_spec`) arrives as JSON and is
realized here, from the store's own tensors, and saved: every tensor, or none if the guard refuses any."""

from __future__ import annotations

import logging
import os

import numpy as np

from wsp.harness.state.edits import EditRefused, EditStore

from wsp.types import Json


logger = logging.getLogger(__name__)


class EditBridge:
    """Parent-side handler for the sandbox's edit requests; proposal paths come from the tensor name."""

    def __init__(self, store: EditStore, proposals_dir: str) -> None:
        """Args:
        store: the EditStore that owns the authoritative edit state.
        proposals_dir: the host folder behind the sandbox's /work/.proposed."""
        self.store, self.proposals_dir = store, proposals_dir

    def __call__(self, rpc_message: Json) -> Json:
        method = rpc_message["method"]
        if method == "save_edit":
            name = rpc_message["name"]
            if not isinstance(name, str) or "/" in name or name.startswith("."):
                raise EditRefused(f"unknown tensor name {name!r}")
            proposal = np.load(os.path.join(self.proposals_dir, name + ".npy"), allow_pickle=False)
            try:
                saved = self.store.save_edit(name, proposal)
            except EditRefused as refusal:
                logger.info("edit of %s refused: %s", name, refusal)
                raise
            logger.info("edit of %s saved (state %s)", name, self.store.state_hash()[:12])
            return saved
        if method == "save_spec":
            tensors = self.store.realize_spec(rpc_message.get("spec"))
            if not tensors:
                raise EditRefused("save_spec: the spec changes nothing (nothing stored)")
            saved_tensors = self.store.save_many(tensors)
            logger.info("spec saved over %d tensors (state %s)", len(saved_tensors), self.store.state_hash()[:12])
            return {"tensors": saved_tensors, "state_hash": self.store.state_hash()}
        if method == "drop_edit":
            self.store.drop_edit(rpc_message["name"])
            logger.info("edit of %s dropped (state %s)", rpc_message["name"], self.store.state_hash()[:12])
            return {"dropped": rpc_message["name"], "state_hash": self.store.state_hash()}
        raise ValueError(f"unknown rpc {method}")
