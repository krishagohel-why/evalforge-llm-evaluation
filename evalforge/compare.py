
def compare_models(model_a_metrics, model_b_metrics):
    metrics = ["accuracy", "precision", "recall", "f1"]

    comparison = {}

    for metric in metrics:
        old_score = model_a_metrics[metric]
        new_score = model_b_metrics[metric]

        difference = round(new_score - old_score, 4)

        if difference > 0:
            status = "Improved"
        elif difference < 0:
            status = "Regressed"
        else:
            status = "Unchanged"

        comparison[metric] = {
            "model_a": old_score,
            "model_b": new_score,
            "difference": difference,
            "status": status
        }

    return comparison
