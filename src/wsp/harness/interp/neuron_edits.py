"""Temporary edits of a loaded model for measurement: MLP neurons scaled through hooks (`Ablator`; the same as
scaling their `down_proj` columns) and single weights scaled or zeroed in place (`Deleter`, `Change`),
each undone afterwards."""

from typing import Any
import torch


class Ablator:
    """Runs the model in padded batches with chosen MLP neurons scaled (zeroed by default) and reads log-probs at chosen
    positions. Scaling a neuron's activation is the same as scaling its `down_proj` column, i.e. a weight edit."""

    def __init__(
        self,
        model: Any,
        width: int,
        pad_id: int,
        batch_size: int,
    ) -> None:
        self.model = model
        self.width = width
        self.pad_id = pad_id
        self.batch_size = batch_size
        self.device = next(model.parameters()).device
        if getattr(model.config, "final_logit_softcapping", None):
            raise ValueError("logits are read as lm_head(final hidden state), which ignores softcapping")
        self.scaled: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self.ablate_positions: torch.Tensor | None = None
        self.handles = [
            layer.mlp.down_proj.register_forward_pre_hook(self._hook(index))
            for index, layer in enumerate(model.model.layers)
        ]

    def _hook(self, layer_index: int) -> Any:
        def hook(_module: Any, args: tuple) -> tuple | None:
            if layer_index not in self.scaled:
                return None
            activation = args[0].clone()
            neurons, factors = self.scaled[layer_index]
            if self.ablate_positions is None:
                activation[..., neurons] = activation[..., neurons] * factors
            else:
                rows = torch.arange(activation.shape[0], device=activation.device)
                at_position = activation[rows, self.ablate_positions]
                at_position[:, neurons] = at_position[:, neurons] * factors
                activation[rows, self.ablate_positions] = at_position
            return (activation,)

        return hook

    def set_factors(self, factors: dict[int, float]) -> None:
        """Multiply each neuron (flat index) by its own factor from now on; an empty mapping restores the model."""
        by_layer: dict[int, list[tuple[int, float]]] = {}
        for neuron, factor in factors.items():
            by_layer.setdefault(neuron // self.width, []).append((neuron % self.width, factor))
        dtype = next(self.model.parameters()).dtype
        self.scaled = {
            layer: (
                torch.tensor([index for index, _ in pairs], device=self.device),
                torch.tensor([factor for _, factor in pairs], device=self.device, dtype=dtype),
            )
            for layer, pairs in by_layer.items()
        }

    def set_scaled(self, flat_neurons: list[int], factor: float) -> None:
        """Multiply these neurons (flat indexes) by `factor` from now on; an empty list restores the model."""
        self.set_factors({neuron: factor for neuron in flat_neurons})

    def set_zeroed(self, flat_neurons: list[int]) -> None:
        """Zero these neurons (flat indexes) from now on; an empty list restores the model."""
        self.set_scaled(flat_neurons, 0.0)

    @torch.no_grad()
    def log_probs(self, rows: list[tuple[list[int], list[int], int | None]]) -> list[torch.Tensor]:
        """Log-probabilities at chosen positions of each sequence.

        Args:
            rows: (token ids, positions to read, position to ablate at or None for every position); in one call either
                every row has an ablation position or none does.

        Returns:
            One [positions, vocab] tensor per row.
        """
        results = []
        for start in range(0, len(rows), self.batch_size):
            batch = rows[start : start + self.batch_size]
            length = max(len(ids) for ids, _, _ in batch)
            input_ids = torch.full((len(batch), length), self.pad_id, dtype=torch.long)
            attention_mask = torch.zeros((len(batch), length), dtype=torch.long)
            for row, (ids, _, _) in enumerate(batch):
                input_ids[row, : len(ids)] = torch.tensor(ids)
                attention_mask[row, : len(ids)] = 1
            positions = [position for _, _, position in batch]
            self.ablate_positions = (
                None if positions[0] is None else torch.tensor(positions, device=self.device, dtype=torch.long)
            )
            try:
                hidden = self.model.model(
                    input_ids=input_ids.to(self.device), attention_mask=attention_mask.to(self.device)
                ).last_hidden_state
            finally:
                self.ablate_positions = None
            # the output layer only at the positions read: the full [batch, length, vocab] logits are large
            for row, (_, read, _) in enumerate(batch):
                results.append(torch.log_softmax(self.model.lm_head(hidden[row, read]).float(), -1))
        return results

    def close(self) -> None:
        """Remove the hooks."""
        for handle in self.handles:
            handle.remove()


class Deleter:
    """Zeroes chosen weights of the model in place and restores them."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.saved: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

    def tensor(self, key: tuple[int, str]) -> torch.Tensor:
        """The weight of (layer, projection)."""
        return getattr(self.model.model.layers[key[0]].mlp, key[1]).weight

    @torch.no_grad()
    def delete(self, keys: list[tuple[int, str]], chosen: torch.Tensor) -> None:
        """Zero the entries `chosen` ([2, n]: key index, flat position) after restoring any earlier deletion."""
        self.restore()
        for key_number in chosen[0].unique().tolist():
            weight = self.tensor(keys[key_number]).view(-1)
            positions = chosen[1][chosen[0] == key_number]
            self.saved.append((weight, positions, weight[positions].clone()))
            weight[positions] = 0

    @torch.no_grad()
    def restore(self) -> None:
        """Put back every deleted entry."""
        for weight, positions, values in reversed(self.saved):
            weight[positions] = values
        self.saved = []


@torch.no_grad()
def apply_stack(model: Any, combination: dict[str, float]) -> None:
    """Scale the `down_proj` columns of a community stack in place (the same edit as the harness writes)."""
    for text, factor in combination.items():
        layer, neuron = (int(part) for part in text.lstrip("L").split("."))
        model.model.layers[layer].mlp.down_proj.weight[:, neuron] *= factor


class Change:
    """In-place changes to MLP weights (entry scalings, column additions) that `restore` undoes."""

    def __init__(self, model: Any) -> None:
        self.model = model
        self.saved: list[tuple[torch.Tensor, torch.Tensor]] = []

    def weight(self, layer: int, name: str) -> torch.Tensor:
        """The weight of (layer, projection)."""
        return getattr(self.model.model.layers[layer].mlp, name).weight

    @torch.no_grad()
    def scale_entries(self, entries: dict[str, list[int]], factor: float) -> None:
        """Multiply the flat entries {"L<layer>.<projection>": positions} by `factor`."""
        for tensor, positions in entries.items():
            layer_text, name = tensor.split(".")
            weight = self.weight(int(layer_text.lstrip("L")), name)
            self.saved.append((weight, weight.detach().clone()))
            flat = weight.view(-1)
            index = torch.tensor(positions, device=flat.device)
            flat[index] = flat[index] * factor

    @torch.no_grad()
    def add_to_columns(self, neurons: list[int], directions: dict[int, torch.Tensor], alpha: float, width: int) -> None:
        """Add alpha * |column| * direction[layer] to the `down_proj` column of each flat neuron."""
        for neuron in neurons:
            layer, column = divmod(neuron, width)
            weight = self.weight(layer, "down_proj")
            self.saved.append((weight, weight.detach().clone()))
            weight[:, column] += alpha * weight[:, column].norm() * directions[layer]

    @torch.no_grad()
    def restore(self) -> None:
        """Undo every change, newest first."""
        for weight, original in reversed(self.saved):
            weight.copy_(original)
        self.saved = []
