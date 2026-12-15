
from evalforge.compare import compare_models

def test_model_comparison():
    model_a = {
        "accuracy": 0.80,
        "precision": 0.75,
        "recall": 0.70,
        "f1": 0.72
    }

    model_b = {
        "accuracy": 0.90,
        "precision": 0.85,
        "recall": 0.80,
        "f1": 0.82
    }

    result = compare_models(model_a, model_b)

    assert result["accuracy"]["status"] == "Improved"
    assert result["accuracy"]["difference"] == 0.10
