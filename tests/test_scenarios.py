import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import scenarios


def test_scenario_counts_and_split_disjoint():
    dev = scenarios.decision_cases("dev")
    heldout = scenarios.decision_cases("heldout")
    assert len(dev) == len(heldout) == 76
    assert len(scenarios.DECISION_SCENARIOS) == 19
    assert not ({c["project"] for c in dev}
                & {c["project"] for c in heldout})
    assert not ({d["subject"] for d in scenarios.DEV_DOMAINS}
                & {d["subject"] for d in scenarios.HELDOUT_DOMAINS})
    stacks = scenarios.stack_cases()
    assert {c["stack"] for c in stacks} >= {
        "mern", "java", "aspnet", "portfolio", "python-api"}
    assert any(c["scenario"] == "api-mismatch" for c in stacks)
    # Real GitHub registry covers the stacks; cloning is opt-in
    # network work, never a unit-test dependency.
    assert {kind for kind, _ in scenarios.REAL_PROJECTS} >= {
        "mern", "java", "aspnet", "portfolio", "frontend", "python"}


def test_dev_scenarios_all_pass():
    results = scenarios.run_scenarios(split="dev")
    summary = scenarios.summarize(results)["dev"]
    assert summary["n"] == 98
    assert summary["failures"] == [], summary
    assert summary["decision_exact"] == 1.0
    for category in ("decision", "retrieval", "stack", "kg",
                     "stores", "reverse", "human", "llm"):
        assert summary["by_category"][category]["rate"] == 1.0


def test_heldout_scenarios_floor_and_named_failures():
    # Held-out is a regression floor, not a tuning set: failures are
    # named and reported, never tuned away in this suite.
    results = scenarios.run_scenarios(split="heldout")
    summary = scenarios.summarize(results)["heldout"]
    assert summary["n"] == 98
    assert summary["pass"] >= 96
    assert summary["decision_exact"] >= 0.97
    assert set(summary["failures"]) <= {
        "heldout-shipment-stub", "heldout-shipment-deleted-symbol"}
    for category in ("retrieval", "stack", "kg", "stores",
                     "reverse", "human", "llm"):
        assert summary["by_category"][category]["rate"] == 1.0


def test_tuning_reads_dev_only_and_restores_defaults():
    import retrieval
    before = (retrieval.DENSE_WEIGHT, retrieval.HEADER_WEIGHT,
              retrieval.BM25_K1, retrieval.BM25_B)
    tuning = scenarios.tune_on_dev(grid=[
        {"DENSE_WEIGHT": 0.0, "HEADER_WEIGHT": 0,
         "BM25_K1": 1.2, "BM25_B": 0.75},
        {"DENSE_WEIGHT": 0.05, "HEADER_WEIGHT": 2,
         "BM25_K1": 1.2, "BM25_B": 0.75}])
    assert tuning["tuned_on"] == "dev only"
    assert tuning["dev_cases"] == 80
    assert len(tuning["grid"]) == 2
    assert all(0.0 <= row["dev_exact"] <= 1.0
               for row in tuning["grid"])
    after = (retrieval.DENSE_WEIGHT, retrieval.HEADER_WEIGHT,
             retrieval.BM25_K1, retrieval.BM25_B)
    assert before == after


def test_report_format_names_failures():
    results = [{"id": "x-1", "split": "dev", "category": "decision",
                "scenario": "stub", "pass": False,
                "reason": "example failure"}]
    text = scenarios.format_report(results)
    assert "FAIL x-1" in text and "not gold" in text
