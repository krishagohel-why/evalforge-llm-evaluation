"""Optional model-graded evaluator backed by a local Ollama server."""
import json
import urllib.request
import urllib.error

class OllamaJudge:
    def __init__(self, model="llama3.2", endpoint="http://localhost:11434/api/generate"):
        self.model = model
        self.endpoint = endpoint

    def grade(self, question, reference_answer, candidate_answer):
        prompt = f"""
You are an impartial evaluator of an assistant answer.
Judge correctness and relevance against the reference. Do not reward verbosity.
Return ONLY valid JSON with keys: score (integer 1 to 5), verdict ("pass" or "fail"),
reason (one short sentence).
A score of 4 or 5 means pass; 1 to 3 means fail.

Question: {question}
Reference answer: {reference_answer}
Candidate answer: {candidate_answer}
"""
        payload = json.dumps({
            "model": self.model,
            "prompt": prompt,
            "stream": False,
            "format": "json"
        }).encode("utf-8")
        request = urllib.request.Request(
            self.endpoint, data=payload,
            headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(request, timeout=90) as response:
                body = json.loads(response.read().decode("utf-8"))
            result = json.loads(body["response"])
            score = int(result["score"])
            if score < 1 or score > 5:
                raise ValueError("Judge score must be between 1 and 5")
            verdict = result["verdict"].lower()
            if verdict not in {"pass", "fail"}:
                raise ValueError("Judge verdict must be pass or fail")
            return {"score": score, "verdict": verdict, "reason": str(result["reason"])}
        except (urllib.error.URLError, TimeoutError) as exc:
            raise RuntimeError(f"Could not reach Ollama at {self.endpoint}: {exc}") from exc
        except (KeyError, ValueError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"Invalid response from judge model: {exc}") from exc
