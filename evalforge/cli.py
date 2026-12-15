
"""Command-line entry point for EvalForge."""
import uuid
from datetime import datetime, timezone
import argparse
import csv
import json
from pathlib import Path

from evalforge.evaluator import evaluate_case
from evalforge.metrics import calculate_metrics
from evalforge.judge import OllamaJudge

def load_jsonl(path):
    cases = []
    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if line.strip():
                try:
                    cases.append(json.loads(line))
                except json.JSONDecodeError as exc:
                    raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
    if not cases:
        raise ValueError("Dataset is empty")
    return cases

def run(dataset, output_dir, use_llm_judge=False, model="llama3.2"):
    cases = load_jsonl(dataset)
    results = [evaluate_case(case) for case in cases]

    if use_llm_judge:
        judge = OllamaJudge(model=model)
        for result, case in zip(results, cases):
            result["llm_judge"] = judge.grade(
                case["question"], case["reference_answer"], case["candidate_answer"]
            )

    metrics = calculate_metrics(
        [item["prediction"] for item in results],
        [item["human_label"] for item in results]
    )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    report = {
    "run_id": str(uuid.uuid4()),
    "timestamp": datetime.now(timezone.utc).isoformat(),
    "dataset": str(dataset),
    "metrics": metrics,
    "results": results
}
    (output_dir / "results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    csv_path = output_dir / "results.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=[
            "id", "prediction", "human_label", "checks", "missing_facts"
        ])
        writer.writeheader()
        for item in results:
            writer.writerow({
                "id": item["id"],
                "prediction": item["prediction"],
                "human_label": item["human_label"],
                "checks": json.dumps(item["checks"]),
                "missing_facts": "; ".join(item["missing_facts"])
            })

    return metrics

def main():
    parser = argparse.ArgumentParser(description="Evaluate LLM responses against a benchmark.")
    parser.add_argument("--dataset", default="data/benchmark.jsonl")
    parser.add_argument("--out", default="reports")
    parser.add_argument("--llm-judge", action="store_true",
                        help="Use a locally running Ollama model as an additional evaluator.")
    parser.add_argument("--ollama-model", default="llama3.2")
    args = parser.parse_args()

    metrics = run(args.dataset, args.out, args.llm_judge, args.ollama_model)
    print("\nEvalForge benchmark complete")
    for name, value in metrics.items():
        print(f"{name:>14}: {value}")
    print(f"\nReports saved to: {args.out}/")

if __name__ == "__main__":
    main()
