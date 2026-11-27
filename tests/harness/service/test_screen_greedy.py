"""Greedy stacking's choice rule, with a fake measurement (no model). Each test says what it pins."""

import numpy as np

from wsp.harness.service import screen

GROUPS = np.array(["add", "add", "add", "sub", "sub"])
BASE_EXACT = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
# what each candidate sets, per problem: "harm" gains the most overall but costs subtraction 50 points
SETS = {"good": {0: 1.0}, "more": {1: 1.0}, "harm": {0: 1.0, 1: 1.0, 2: 1.0, 3: 0.0}}


def measures(exact):
    return {"exact": exact, "answer_logprob": exact.copy(), "margin": exact.copy()}


class FakeSlice:
    items = [{}] * 5
    groups = GROUPS
    base = measures(BASE_EXACT)


def fake_measured(spec, on):
    exact = BASE_EXACT.copy()
    for piece in spec:
        for problem, value in SETS[piece["tensor"]].items():
            exact[problem] = value
    return screen.changes(measures(exact), on.base, on.groups)


def candidates(*names):
    return [{"name": name, "spec": [{"tensor": name, "entries": [0], "factor": 0}]} for name in names]


def test_greedy_skips_a_candidate_that_costs_an_operation_more_than_the_cap_and_stops_without_gain():
    # Pins the rule: best pooled gain among candidates keeping every operation above -max_group_loss; stop at no gain.
    settings = {"steps": 5, "max_group_loss": 10.0}
    result = screen.greedy(candidates("good", "harm", "more"), settings, fake_measured, FakeSlice(), None)
    assert [step["added"] for step in result["greedy"]] == ["good", "more"]
    assert [piece["tensor"] for piece in result["stack_spec"]] == ["good", "more"]
    assert [step["exact_points"][0] for step in result["greedy"]] == [20.0, 40.0]
    assert "harm" in result["greedy"][0]["skipped"] and result["stop"] == "no candidate could be added"
