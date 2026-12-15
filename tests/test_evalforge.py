import pytest
from evalforge.evaluator import evaluate_case
from evalforge.metrics import calculate_metrics

def sample_case():
    return {
        "id": "test-1",
        "question": "What is Python?",
        "candidate_answer": "Python is a programming language used for automation.",
        "required_facts": ["programming language"],
        "forbidden_phrases": ["guaranteed cure"],
        "min_answer_length": 10,
        "human_label": "pass"
    }

def test_deterministic_checker_passes_valid_answer():
    result = evaluate_case(sample_case())
    assert result["prediction"] == "pass"
    assert all(result["checks"].values())

def test_checker_fails_when_required_fact_is_missing():
    case = sample_case()
    case["candidate_answer"] = "It is useful for many different tasks."
    result = evaluate_case(case)
    assert result["prediction"] == "fail"
    assert "programming language" in result["missing_facts"]

def test_metrics_against_human_labels():
    metrics = calculate_metrics(
        ["pass", "fail", "pass", "fail"],
        ["pass", "fail", "fail", "fail"]
    )
    assert metrics["accuracy"] == 0.75
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 1.0

def test_metrics_reject_invalid_labels():
    with pytest.raises(ValueError):
        calculate_metrics(["yes"], ["pass"])
