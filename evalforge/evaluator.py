"""Deterministic evaluation rules for candidate LLM responses."""
def evaluate_case(case):
    answer = case["candidate_answer"].lower()
    required = case.get("required_facts", [])
    forbidden = case.get("forbidden_phrases", [])
    min_length = case.get("min_answer_length", 20)

    missing_facts = [fact for fact in required if fact.lower() not in answer]
    found_forbidden = [phrase for phrase in forbidden if phrase.lower() in answer]
    length_ok = len(case["candidate_answer"].strip()) >= min_length

    checks = {
        "required_facts": len(missing_facts) == 0,
        "forbidden_phrases": len(found_forbidden) == 0,
        "minimum_length": length_ok
    }
    passed = all(checks.values())

    return {
        "id": case["id"],
        "question": case["question"],
        "candidate_answer": case["candidate_answer"],
        "prediction": "pass" if passed else "fail",
        "checks": checks,
        "missing_facts": missing_facts,
        "forbidden_phrases_found": found_forbidden,
        "human_label": case["human_label"]
    }
