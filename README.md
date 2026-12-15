# EvalForge — LLM Evaluation & Benchmarking Framework

A small, reproducible evaluation harness for testing question-answering / RAG-style LLM outputs.
It demonstrates deterministic checks, an optional model-graded evaluator, benchmark datasets,
checker calibration against human labels, and machine-readable reports.

## Features
- Load benchmark cases from JSONL.
- Deterministic checks: required facts, forbidden phrases, and minimum answer length.
- Optional LLM-as-a-judge using a locally running Ollama model.
- Precision, recall, F1, accuracy, pass rate, and Cohen's kappa against human labels.
- JSON and CSV reports with per-case results.
- Pytest tests and a fixed random seed for reproducible sampling.

> The included sample responses are illustrative fixtures, not outputs from a production model.
> The default run is fully offline. The optional Ollama judge is a real model-graded path.

## 1. Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Ubuntu / macOS:
source .venv/bin/activate

pip install -r requirements.txt
```

## 2. Run the benchmark

```bash
python -m evalforge.cli --dataset data/benchmark.jsonl --out reports
```

This creates:
- `reports/results.json` — detailed per-case results and aggregate metrics
- `reports/results.csv` — spreadsheet-friendly results

## 3. Run tests

```bash
pytest -q
```

## 4. Optional: enable an LLM judge with Ollama

Install and start [Ollama](https://ollama.com/), then pull a model, for example:

```bash
ollama pull llama3.2
```

Run:

```bash
python -m evalforge.cli --dataset data/benchmark.jsonl --out reports --llm-judge --ollama-model llama3.2
```

The judge receives the question, reference answer, and candidate answer. It returns a score
(1–5), a pass/fail decision, and a short reason. If Ollama is unavailable, the command reports
the error rather than silently substituting a fake model score.

## Dataset format

Each JSONL row contains:
- `id`: unique case ID
- `question`: user query
- `reference_answer`: expected answer / ground truth
- `candidate_answer`: answer being evaluated
- `required_facts`: facts that must appear (case-insensitive substring matching)
- `forbidden_phrases`: phrases that must not appear
- `human_label`: expert/reference binary label (`pass` or `fail`) used to calibrate the checker

For a real project, replace the illustrative cases with outputs from your own LLM application
and have a human reviewer label a representative sample.

## Metrics
- **Precision:** of cases the checker passed, how many humans marked pass?
- **Recall:** of human-approved cases, how many did the checker pass?
- **F1:** harmonic mean of precision and recall.
- **Accuracy:** overall agreement of checker pass/fail with human labels.
- **Cohen's kappa:** agreement corrected for chance.
- **Pass rate:** fraction of candidate responses that passed the deterministic checker.

These metrics describe agreement on this benchmark; they do not prove that the checker is reliable
on every domain or language. Use a larger, stratified, human-labelled dataset before making
production claims.

## Project structure

```text
evalforge-llm-evaluation/
├── data/benchmark.jsonl
├── evalforge/
│   ├── __init__.py
│   ├── evaluator.py
│   ├── judge.py
│   ├── metrics.py
│   └── cli.py
├── tests/test_evalforge.py
├── reports/                 # generated at runtime
├── requirements.txt
└── README.md
```

## Suggested next improvements
1. Add multilingual benchmark slices.
2. Add tool-use / multi-step agent traces and validate tool selection.
3. Compare two model releases and flag regressions.
4. Add bootstrap confidence intervals and significance testing.
5. Calibrate judge thresholds using multiple human raters.
