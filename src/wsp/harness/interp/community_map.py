"""Neuron communities as in Goodfire's method: co-occurrence graph of top-attributed neurons, Leiden clustering at
several resolutions, and causal tests (necessity, layer necessity, subspan sufficiency) against matched controls."""

from collections import Counter
import argparse
import igraph
import leidenalg
import math
import networkx as nx
import numpy as np
import random
import torch
from wsp.harness.interp import encoding, neuron_edits


def frequent_neurons(sets: list[set[int]], share: float) -> list[int]:
    """The neurons in the top-k of more than `share` of the units, sorted."""
    frequency = Counter(neuron for unit_set in sets for neuron in unit_set)
    return sorted(neuron for neuron, count in frequency.items() if count / len(sets) > share)


def subspans(layers: list[int], max_length: int) -> list[list[int]]:
    """Contiguous runs of the ordered layer list, from one layer up to `max_length` layers (0 = any length)."""
    limit = len(layers) if max_length <= 0 else min(max_length, len(layers))
    return [
        layers[start : start + length] for length in range(1, limit + 1) for start in range(len(layers) - length + 1)
    ]


def layer_matched_random(
    community: list[int],
    excluded: list[int],
    width: int,
    generator: random.Random,
) -> list[int]:
    """A random neuron set with the same number of neurons per layer as the community, disjoint from it and from
    `excluded`."""
    members = set(community) | set(excluded)
    chosen = []
    for layer, count in Counter(neuron // width for neuron in community).items():
        pool = [layer * width + index for index in range(width) if layer * width + index not in members]
        chosen.extend(generator.sample(pool, count))
    return chosen


def size_bin(size: int) -> int:
    """Index of the size bin that holds `size`."""
    return next(index for index, (low, high) in enumerate(SIZE_BINS) if low <= size <= high)


def frequent_in_every_group(groups: dict[str, list[set[int]]], share: float) -> list[int]:
    """The neurons frequent (see `frequent_neurons`) in every group of units: always-on across kinds of input."""
    common: set[int] | None = None
    for sets in groups.values():
        frequent = set(frequent_neurons(sets, share))
        common = frequent if common is None else common & frequent
    return sorted(common or set())


def partition(
    graph: nx.Graph,
    method: str,
    resolution: float,
    seed: int,
) -> list[set[int]]:
    """One partition of the graph's nodes: Leiden with the Constant Potts Model, or Louvain modularity."""
    if method == "louvain":
        return [
            set(part)
            for part in nx.community.louvain_communities(graph, weight="weight", resolution=resolution, seed=seed)
        ]
    nodes = list(graph.nodes)
    index = {node: position for position, node in enumerate(nodes)}
    edges = list(graph.edges(data="weight"))
    converted = igraph.Graph(n=len(nodes), edges=[(index[first], index[second]) for first, second, _ in edges])
    converted.es["weight"] = [weight for _, _, weight in edges]
    found = leidenalg.find_partition(
        converted,
        leidenalg.CPMVertexPartition,
        weights="weight",
        resolution_parameter=resolution,
        seed=seed,
        n_iterations=-1,
    )
    return [{nodes[member] for member in part} for part in found]


DEFAULT_RESOLUTIONS = {"leiden": [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0], "louvain": [1.0, 2.0, 4.0, 8.0]}


def find_communities(
    graph: nx.Graph,
    method: str,
    resolutions: list[float],
    max_size: int,
    seed: int,
) -> list[dict]:
    """Communities at every resolution (coarse to fine), pooled and deduplicated, with their place in the hierarchy.

    Args:
        graph: the co-occurrence graph.
        method: "leiden" or "louvain".
        resolutions: resolutions from coarse (large communities) to fine (small ones).
        max_size: largest community kept; 0 keeps every size.
        seed: clustering seed.

    Returns:
        One dict per community, in order of first appearance: `members` (sorted flat indexes), `resolution` (the
        coarsest where it appears), `parent` (index of the community at the next coarser resolution holding most of its
        members, None at the coarsest level or when that community was not kept) and `parent_share` (the share of
        members in the parent).
    """
    communities: list[dict] = []
    index_of: dict[tuple[int, ...], int] = {}
    previous: list[set[int]] = []
    for resolution in resolutions:
        current = partition(graph, method, resolution, seed)
        for part in current:
            key = tuple(sorted(part))
            if len(part) < 2 or (max_size and len(part) > max_size) or key in index_of:
                continue
            parent, parent_share = None, 0.0
            if previous:
                holder = max(previous, key=lambda candidate: len(candidate & part))
                parent = index_of.get(tuple(sorted(holder)))
                parent_share = len(holder & part) / len(part)
            index_of[key] = len(communities)
            communities.append(
                {"members": list(key), "resolution": resolution, "parent": parent, "parent_share": parent_share}
            )
        previous = current
    return communities


def complement_in_layers(
    layers: list[int],
    spared: set[int],
    width: int,
) -> list[int]:
    """Every neuron in `layers` except the `spared` ones."""
    return [layer * width + index for layer in layers for index in range(width) if layer * width + index not in spared]


def frequency_matched(
    community: list[int],
    excluded: list[int],
    frequency: Counter,
    width: int,
    generator: random.Random,
) -> list[int]:
    """For each member, a neuron of the same layer outside the community and `excluded` whose top-k frequency on the
    discovery units is closest (ties broken at random): a control as important as the community by attribution, but
    not grouped by co-occurrence."""
    taken = set(community) | set(excluded)
    chosen = []
    for member in community:
        layer = member // width
        candidates = [layer * width + index for index in range(width) if layer * width + index not in taken]
        generator.shuffle(candidates)
        best = min(candidates, key=lambda neuron: abs(frequency[neuron] - frequency[member]))
        chosen.append(best)
        taken.add(best)
    return chosen


def build_graph(
    sets: list[set[int]],
    always_on: list[int],
    drop_always_on: bool,
    min_count: int,
    min_z: float,
) -> nx.Graph:
    """The co-occurrence graph: neurons are nodes, edge weight is the z-score of the co-occurrence count.

    Args:
        sets: each unit's top-k neurons as flat indexes.
        always_on: the always-on neurons.
        drop_always_on: remove the always-on neurons before building the graph.
        min_count: minimum co-occurrence count for an edge.
        min_z: minimum co-occurrence z-score for an edge.

    Returns:
        The graph without isolated nodes.
    """
    frequency = Counter(neuron for unit_set in sets for neuron in unit_set)
    total = len(sets)
    excluded = set(always_on) if drop_always_on else set()
    nodes = sorted(neuron for neuron, count in frequency.items() if count >= min_count and neuron not in excluded)
    column = {neuron: index for index, neuron in enumerate(nodes)}
    indicator = np.zeros((total, len(nodes)), dtype=np.float32)
    for row, unit_set in enumerate(sets):
        for neuron in unit_set:
            if neuron in column:
                indicator[row, column[neuron]] = 1.0
    counts = indicator.T @ indicator
    rates = indicator.mean(0)
    expected = total * np.outer(rates, rates)
    joint = np.outer(rates, rates)
    z_scores = (counts - expected) / np.sqrt(np.maximum(total * joint * (1 - joint), 1e-12))
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    first, second = np.nonzero(np.triu((counts >= min_count) & (z_scores >= min_z), k=1))
    for row, col in zip(first.tolist(), second.tolist(), strict=True):
        graph.add_edge(nodes[row], nodes[col], weight=float(z_scores[row, col]))
    graph.remove_nodes_from([node for node in list(graph.nodes) if graph.degree(node) == 0])
    return graph


def parse_label(text: str, width: int) -> int:
    """The flat index of `L<layer>.<neuron>`."""
    layer, neuron = text.lstrip("L").split(".")
    return int(layer) * width + int(neuron)


def label(neuron: int, width: int) -> str:
    """`L<layer>.<neuron>`."""
    return f"L{neuron // width}.{neuron % width}"


def choose_tested(
    candidates: list[int],
    sizes: list[int],
    count: int,
) -> list[int]:
    """Up to `count` communities, taken in turn from each size bin, each bin in the given (most engaged first) order."""
    queues: list[list[int]] = [[] for _ in SIZE_BINS]
    for index in candidates:
        queues[size_bin(sizes[index])].append(index)
    chosen: list[int] = []
    while len(chosen) < count and any(queues):
        for queue in queues:
            if queue and len(chosen) < count:
                chosen.append(queue.pop(0))
    return chosen


def reference_log_probs(
    ablator: neuron_edits.Ablator,
    problems: list[dict],
    units: list[dict],
) -> torch.Tensor:
    """Unablated log-probs of every unit's digit position, [units, vocab]."""
    ablator.set_zeroed([])
    rows, where = encoding.unit_rows(problems, units, list(range(len(units))), "all")
    outputs = ablator.log_probs(rows)
    return torch.stack([outputs[row][read] for row, read in where])


class SpanTester:
    """Runs the subspan tests for a neuron set and caches layer necessity, which depends only on the layers and unit."""

    def __init__(
        self,
        ablator: neuron_edits.Ablator,
        problems: list[dict],
        units: list[dict],
        base: torch.Tensor,
        always_on: set[int],
        width: int,
        args: argparse.Namespace,
    ) -> None:
        self.ablator = ablator
        self.problems = problems
        self.units = units
        self.base = base
        self.always_on = always_on
        self.width = width
        self.args = args
        self.layer_cache: dict[tuple[tuple[int, ...], int], float] = {}

    def _kl(self, unit_ids: list[int], zeroed: list[int]) -> list[float]:
        kls, _ = measure(self.ablator, self.problems, self.units, unit_ids, self.base, zeroed, self.args.ablate_at)
        return kls

    def layer_necessity(self, layers: list[int], unit_ids: list[int]) -> list[float]:
        """KL from zeroing every neuron in `layers` except the always-on ones."""
        key = tuple(layers)
        missing = [unit_id for unit_id in unit_ids if (key, unit_id) not in self.layer_cache]
        if missing:
            zeroed = complement_in_layers(layers, self.always_on, self.width)
            for unit_id, value in zip(missing, self._kl(missing, zeroed), strict=True):
                self.layer_cache[(key, unit_id)] = value
        return [self.layer_cache[(key, unit_id)] for unit_id in unit_ids]

    def run(self, members: list[int], unit_ids: list[int]) -> dict:
        """Subspan tests of one neuron set.

        Args:
            members: the set's flat neuron indexes.
            unit_ids: the units to test on.

        Returns:
            `explained` (per unit), `spans` (number tested), `gated_share` (share of unit-span pairs where the layers
            are necessary) and `best_sufficiency` (per unit, the lowest sufficiency KL over spans whose layers are
            necessary; None when no span is).
        """
        layers = sorted({neuron // self.width for neuron in members})
        explained = [False] * len(unit_ids)
        best: list[float | None] = [None] * len(unit_ids)
        spans = subspans(layers, self.args.max_span_layers)
        gated = 0
        for span in spans:
            in_span = [neuron for neuron in members if neuron // self.width in span]
            necessity = self._kl(unit_ids, in_span)
            layer_necessity = self.layer_necessity(span, unit_ids)
            sufficiency = self._kl(unit_ids, complement_in_layers(span, set(in_span) | self.always_on, self.width))
            passes = explained_by_span(
                necessity, layer_necessity, sufficiency, self.args.tau_necessity, self.args.tau_sufficiency
            )
            for position in range(len(unit_ids)):
                explained[position] = explained[position] or passes[position]
                if layer_necessity[position] >= self.args.tau_necessity:
                    gated += 1
                    current = best[position]
                    best[position] = sufficiency[position] if current is None else min(current, sufficiency[position])
        return {
            "explained": explained,
            "spans": len(spans),
            "gated_share": gated / max(1, len(spans) * len(unit_ids)),
            "best_sufficiency": best,
        }


def engaged(
    members: list[int],
    unit_set: set[int],
    share: float,
    always_on: set[int],
) -> bool:
    """A community is engaged on a unit when at least `share` of its members, and at least two, are in the unit's top-k.

    Always-on members are in most units' top-k, so they are not counted when at least two other members remain.
    """
    counted = core_members(members, always_on)
    if len(counted) < 2:
        counted = members
    return len(unit_set.intersection(counted)) >= max(2, math.ceil(share * len(counted)))


def measure(
    ablator: neuron_edits.Ablator,
    problems: list[dict],
    units: list[dict],
    unit_ids: list[int],
    base: torch.Tensor,
    zeroed: list[int],
    ablate_at: str,
) -> tuple[list[float], list[float]]:
    """KL(base || ablated) of the digit distribution and the change of the gold log-prob, per unit.

    Args:
        ablator: the hooked model.
        problems: encoded test problems.
        units: the test units.
        unit_ids: indexes into `units` to measure.
        base: unablated log-probs, [units, vocab].
        zeroed: the flat neuron indexes to zero.
        ablate_at: "all" or "digit" (see `unit_rows`).

    Returns:
        (kl, gold change) lists, one value per unit id.
    """
    rows, where = encoding.unit_rows(problems, units, unit_ids, ablate_at)
    ablator.set_zeroed(zeroed)
    try:
        outputs = ablator.log_probs(rows)
    finally:
        ablator.set_zeroed([])
    kls, changes = [], []
    for unit_id, (row, read) in zip(unit_ids, where, strict=True):
        problem = problems[units[unit_id]["problem"]]
        gold = problem["ids"][encoding.unit_position(problem, units[unit_id]) + 1]
        reference, ablated = base[unit_id], outputs[row][read]
        kls.append(float((reference.exp() * (reference - ablated)).sum()))
        changes.append(float(ablated[gold] - reference[gold]))
    return kls, changes


def explained_by_span(
    necessity: list[float],
    layer_necessity: list[float],
    sufficiency: list[float],
    tau_necessity: float,
    tau_sufficiency: float,
) -> list[bool]:
    """Per unit, whether one subspan passes the three tests: the set is necessary, the layers are necessary, and the
    set (with the always-on neurons) is sufficient."""
    return [
        set_kl >= tau_necessity and layers_kl >= tau_necessity and kept_kl <= tau_sufficiency
        for set_kl, layers_kl, kept_kl in zip(necessity, layer_necessity, sufficiency, strict=True)
    ]


def bin_label(index: int) -> str:
    """`2-16`, `17-128` or `>128`."""
    low, high = SIZE_BINS[index]
    return f">{low - 1}" if high >= 10**9 else f"{low}-{high}"


SIZE_BINS = ((2, 16), (17, 128), (129, 10**9))


def core_members(members: list[int], always_on: set[int]) -> list[int]:
    """The members that are not always-on."""
    return [neuron for neuron in members if neuron not in always_on]
