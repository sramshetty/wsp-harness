"""Checks of the neuron-community code (`wsp.harness.interp`): graph, clustering hierarchy, subspan logic and the
batched ablation."""

import itertools
import random

import networkx as nx
import pytest
import torch

from wsp.harness.interp import community_map, encoding, neuron_edits


# ---------------------------------------------------------------------------------------------------------------------
# Graph, clustering and selection
# ---------------------------------------------------------------------------------------------------------------------


def planted_unit_sets(seed=0):
    """Units that each fire most of one of six neuron groups, plus noise and two always-on neurons: 999 fires in every
    unit (no co-occurrence signal, so it never gets an edge) and 998 in about 40%, always with the first group.

    Six groups keep each group member under the always-on share (it fires in about 12% of units)."""
    generator = random.Random(seed)
    groups = [list(range(start, start + 8)) for start in range(0, 120, 20)]
    sets = []
    for unit in range(1200):
        members = set(generator.sample(groups[unit % len(groups)], 6)) | {999}
        if unit % len(groups) == 0 or unit % 4 == 1:
            members.add(998)  # always-on (about 40% of units) but tied to the first group
        members |= {generator.randrange(200, 400)}
        sets.append(members)
    return sets, set(groups[0]), set(groups[1])


def test_always_on_neurons_stay_in_the_graph_unless_dropped():
    sets, first_group, _ = planted_unit_sets()
    always_on = community_map.frequent_neurons(sets, 0.2)
    assert always_on == [998, 999]
    kept_graph = community_map.build_graph(sets, always_on, False, 5, 4.0)
    dropped_graph = community_map.build_graph(sets, always_on, True, 5, 4.0)
    assert 998 in kept_graph.nodes and 998 not in dropped_graph.nodes
    assert 999 not in kept_graph.nodes  # fires everywhere, so it co-occurs with nothing more than chance
    found = [
        set(community["members"]) for community in community_map.find_communities(kept_graph, "leiden", [2.0], 0, 0)
    ]
    assert first_group | {998} in found


@pytest.mark.parametrize("method", ["leiden", "louvain"])
def test_planted_groups_are_recovered(method):
    sets, first_group, second_group = planted_unit_sets()
    graph = community_map.build_graph(sets, community_map.frequent_neurons(sets, 0.2), True, 5, 4.0)
    resolutions = [2.0] if method == "leiden" else [1.0]
    found = [
        set(community["members"]) for community in community_map.find_communities(graph, method, resolutions, 0, 0)
    ]
    if method == "leiden":
        assert first_group in found and second_group in found
    else:  # modularity may attach a stray noise neuron to a group
        for group in (first_group, second_group):
            assert any(group <= community and len(community) <= len(group) + 2 for community in found)


def two_joined_cliques():
    """Two cliques of six (edge weight 10) with every pair across them joined by weight 1: one community when the CPM
    resolution is below 1, two above it."""
    graph = nx.Graph()
    left, right = range(0, 6), range(10, 16)
    for clique in (left, right):
        graph.add_edges_from(itertools.combinations(clique, 2), weight=10.0)
    graph.add_edges_from(itertools.product(left, right), weight=1.0)
    return graph, set(left), set(right)


def test_finer_communities_point_to_the_coarser_one_holding_them():
    graph, left, right = two_joined_cliques()
    found = community_map.find_communities(graph, "leiden", [0.5, 5.0], 0, 0)
    assert found[0]["members"] == sorted(left | right) and found[0]["parent"] is None
    assert {frozenset(community["members"]) for community in found[1:]} == {frozenset(left), frozenset(right)}
    assert all((community["parent"], community["parent_share"]) == (0, 1.0) for community in found[1:])


def test_max_size_zero_keeps_every_size_and_a_limit_drops_large_ones():
    graph, left, right = two_joined_cliques()
    unlimited = community_map.find_communities(graph, "leiden", [0.5, 5.0], 0, 0)
    limited = community_map.find_communities(graph, "leiden", [0.5, 5.0], 6, 0)
    assert len(unlimited) == 3
    assert {frozenset(community["members"]) for community in limited} == {frozenset(left), frozenset(right)}
    assert all(community["parent"] is None for community in limited)  # their parent was too large to keep


def test_always_on_means_frequent_in_every_group():
    groups = {
        "add": [{1, 2}, {1, 3}, {1, 2}],
        "mul": [{1, 2}, {1, 4}, {2, 5}],
        "text": [{1, 9}, {1, 8}, {7, 6}],
    }
    assert community_map.frequent_in_every_group(groups, 0.5) == [1]  # 2 is frequent in arithmetic only


def test_engagement_does_not_count_always_on_members():
    members = [1, 2, 3, 4, 99]
    assert not community_map.engaged(members, {99, 1}, 0.25, {99})
    assert community_map.engaged(members, {99, 1, 2}, 0.25, {99})
    assert community_map.engaged([1, 99], {1, 99}, 0.25, {99})  # fewer than two other members: every member counts


def test_tested_communities_are_spread_over_size_bins():
    sizes = [3, 4, 5, 40, 50, 200]
    chosen = community_map.choose_tested([0, 1, 2, 3, 4, 5], sizes, 4)
    assert chosen == [0, 3, 5, 1]


# ---------------------------------------------------------------------------------------------------------------------
# Subspans
# ---------------------------------------------------------------------------------------------------------------------


def test_subspans_are_contiguous_runs_of_the_community_layers():
    assert community_map.subspans([2, 5, 9], 0) == [[2], [5], [9], [2, 5], [5, 9], [2, 5, 9]]
    assert community_map.subspans([2, 5, 9], 2) == [[2], [5], [9], [2, 5], [5, 9]]


def test_a_unit_is_explained_only_when_all_three_tests_pass():
    necessity = [1.0, 0.1, 1.0, 1.0]
    layer_necessity = [1.0, 1.0, 0.1, 1.0]
    sufficiency = [0.1, 0.1, 0.1, 0.5]
    assert community_map.explained_by_span(necessity, layer_necessity, sufficiency, 0.7, 0.2) == [
        True,
        False,
        False,
        False,
    ]


def test_complement_spares_the_given_neurons_in_the_given_layers():
    width = 4
    assert community_map.complement_in_layers([1, 3], {5, 13, 14}, width) == [4, 6, 7, 12, 15]


# ---------------------------------------------------------------------------------------------------------------------
# Batched ablation on a tiny random Gemma 3
# ---------------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_model():
    from transformers import Gemma3ForCausalLM, Gemma3TextConfig

    torch.manual_seed(0)
    config = Gemma3TextConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=24,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        sliding_window=4,
        max_position_embeddings=64,
        attn_implementation="eager",
    )
    model = Gemma3ForCausalLM(config).float().eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def tiny_problems():
    generator = random.Random(1)
    problems = []
    for length in (7, 10, 12):
        ids = [2] + [generator.randrange(3, 64) for _ in range(length - 1)]
        problems.append({"item": {"op": "mul"}, "ids": ids, "positions": [length - 3, length - 2]})
    units = [{"problem": index, "place": place} for index in range(3) for place in (0, 1)]
    return problems, units


def plain_log_probs(model, ids, position):
    logits = model(input_ids=torch.tensor([ids])).logits[0, position]
    return torch.log_softmax(logits.float(), -1)


def test_padded_batches_match_single_sequences(tiny_model):
    problems, units = tiny_problems()
    ablator = neuron_edits.Ablator(tiny_model, 24, 0, batch_size=3)
    try:
        base = community_map.reference_log_probs(ablator, problems, units)
    finally:
        ablator.close()
    for unit_id, unit in enumerate(units):
        problem = problems[unit["problem"]]
        expected = plain_log_probs(tiny_model, problem["ids"], encoding.unit_position(problem, unit))
        assert torch.allclose(base[unit_id], expected, atol=1e-5)


def test_zeroing_neurons_equals_zeroing_their_down_proj_columns(tiny_model):
    problems, units = tiny_problems()
    zeroed = [1 * 24 + 3, 1 * 24 + 7, 2 * 24 + 0]
    ablator = neuron_edits.Ablator(tiny_model, 24, 0, batch_size=2)
    try:
        base = community_map.reference_log_probs(ablator, problems, units)
        kls, _ = community_map.measure(ablator, problems, units, list(range(len(units))), base, zeroed, "all")
        nothing, _ = community_map.measure(ablator, problems, units, list(range(len(units))), base, [], "all")
    finally:
        ablator.close()
    assert max(nothing) < 1e-6
    edited = __import__("copy").deepcopy(tiny_model)
    for neuron in zeroed:
        edited.model.layers[neuron // 24].mlp.down_proj.weight[:, neuron % 24] = 0
    for unit_id, unit in enumerate(units):
        problem = problems[unit["problem"]]
        position = encoding.unit_position(problem, unit)
        reference = plain_log_probs(tiny_model, problem["ids"], position)
        ablated = plain_log_probs(edited, problem["ids"], position)
        expected_kl = float((reference.exp() * (reference - ablated)).sum())
        assert kls[unit_id] == pytest.approx(expected_kl, abs=1e-5)
        assert expected_kl > 0


def test_scaling_neurons_equals_scaling_their_down_proj_columns(tiny_model):
    problems, units = tiny_problems()
    scaled = [0 * 24 + 5, 2 * 24 + 11]
    ablator = neuron_edits.Ablator(tiny_model, 24, 0, batch_size=4)
    try:
        ablator.set_scaled(scaled, 1.7)
        rows = [(problem["ids"], problem["positions"], None) for problem in problems]
        hooked = ablator.log_probs(rows)
    finally:
        ablator.close()
    edited = __import__("copy").deepcopy(tiny_model)
    for neuron in scaled:
        edited.model.layers[neuron // 24].mlp.down_proj.weight[:, neuron % 24] *= 1.7
    for problem, output in zip(problems, hooked):
        for read, position in enumerate(problem["positions"]):
            assert torch.allclose(output[read], plain_log_probs(edited, problem["ids"], position), atol=1e-5)


def test_per_neuron_factors_equal_editing_each_column(tiny_model):
    problems, _ = tiny_problems()
    factors = {0 * 24 + 5: 0.0, 1 * 24 + 2: 1.5, 1 * 24 + 9: 0.5}
    ablator = neuron_edits.Ablator(tiny_model, 24, 0, batch_size=4)
    try:
        ablator.set_factors(factors)
        hooked = ablator.log_probs([(problem["ids"], problem["positions"], None) for problem in problems])
    finally:
        ablator.close()
    edited = __import__("copy").deepcopy(tiny_model)
    for neuron, factor in factors.items():
        edited.model.layers[neuron // 24].mlp.down_proj.weight[:, neuron % 24] *= factor
    for problem, output in zip(problems, hooked):
        for read, position in enumerate(problem["positions"]):
            assert torch.allclose(output[read], plain_log_probs(edited, problem["ids"], position), atol=1e-5)


def test_digit_ablation_touches_only_the_digit_position(tiny_model):
    problems, units = tiny_problems()
    zeroed = list(range(24, 48))  # all of layer 1
    ablator = neuron_edits.Ablator(tiny_model, 24, 0, batch_size=4)
    try:
        ablator.set_zeroed(zeroed)
        problem = problems[2]
        position = problem["positions"][0]
        earlier = position - 1
        digit_only = ablator.log_probs([(problem["ids"], [earlier, position], position)])[0]
        everywhere = ablator.log_probs([(problem["ids"], [earlier, position], None)])[0]
        ablator.set_zeroed([])
        clean = ablator.log_probs([(problem["ids"], [earlier, position], None)])[0]
    finally:
        ablator.close()
    assert torch.allclose(digit_only[0], clean[0], atol=1e-6)  # an earlier position is not ablated
    assert not torch.allclose(digit_only[1], clean[1], atol=1e-4)  # the digit position is
    assert not torch.allclose(everywhere[1], digit_only[1], atol=1e-4)  # ablating every position differs again
