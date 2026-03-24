"""Multi-LLM rating module for interestingness evaluation."""
import json
import re
import time
import numpy as np
from openai import OpenAI
from config import LLM_PANEL, INTERESTINGNESS_PROMPT, OPENAI_API_KEY, OPENROUTER_KEY


# Initialize clients
openai_client = OpenAI(api_key=OPENAI_API_KEY)
openrouter_client = OpenAI(
    api_key=OPENROUTER_KEY,
    base_url="https://openrouter.ai/api/v1",
)


def extract_json(text: str) -> dict:
    """Robustly extract JSON from LLM response, handling various formats."""
    if not text:
        raise ValueError("Empty response")

    # Try direct parse first
    try:
        return json.loads(text.strip())
    except json.JSONDecodeError:
        pass

    # Try extracting from markdown code block
    code_block = re.search(r'```(?:json)?\s*\n?(.*?)\n?```', text, re.DOTALL)
    if code_block:
        try:
            return json.loads(code_block.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Try finding JSON object pattern anywhere in text
    json_match = re.search(r'\{[^{}]*"score"\s*:\s*\d+[^{}]*\}', text, re.DOTALL)
    if json_match:
        try:
            return json.loads(json_match.group(0))
        except json.JSONDecodeError:
            pass

    # Last resort: extract score with regex
    score_match = re.search(r'"?score"?\s*[:=]\s*(\d+)', text)
    reason_match = re.search(r'"?brief_reason"?\s*[:=]\s*"([^"]*)"', text)
    if score_match:
        return {
            "score": int(score_match.group(1)),
            "brief_reason": reason_match.group(1) if reason_match else "",
        }

    raise ValueError(f"Could not extract JSON from: {text[:200]}")


def rate_text(text: str, model_name: str, max_retries: int = 3) -> dict:
    """Rate a text for interestingness using a specific LLM.

    Returns dict with 'score' (int 1-10), 'brief_reason' (str), 'model' (str).
    """
    cfg = LLM_PANEL[model_name]
    client = openai_client if cfg["provider"] == "openai" else openrouter_client
    prompt = INTERESTINGNESS_PROMPT.format(text=text[:3000])

    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=cfg["model"],
                messages=[{"role": "user", "content": prompt}],
                temperature=0,
                max_tokens=200,
            )
            content = response.choices[0].message.content
            if content is None:
                raise ValueError("Response content is None")
            parsed = extract_json(content.strip())
            score = int(parsed["score"])
            score = max(1, min(10, score))
            return {
                "score": score,
                "brief_reason": parsed.get("brief_reason", ""),
                "model": model_name,
            }
        except Exception as e:
            if attempt < max_retries - 1:
                time.sleep(2 ** (attempt + 1))
            else:
                print(f"  Failed {model_name} after {max_retries} attempts: {e}")
                return {"score": None, "brief_reason": str(e), "model": model_name}
    return {"score": None, "brief_reason": "unknown error", "model": model_name}


def rate_text_all_models(text: str, text_id: str) -> dict:
    """Rate a text using all models in the panel.

    Returns dict with text_id, ratings from each model, and agreement metrics.
    """
    ratings = {}
    for model_name in LLM_PANEL:
        result = rate_text(text, model_name)
        ratings[model_name] = result
        time.sleep(0.2)

    # Compute agreement metrics
    scores = [r["score"] for r in ratings.values() if r["score"] is not None]

    if len(scores) >= 2:
        metrics = {
            "mean_score": float(np.mean(scores)),
            "variance": float(np.var(scores)),
            "std": float(np.std(scores)),
            "range": max(scores) - min(scores),
            "n_valid": len(scores),
        }
    else:
        metrics = {"mean_score": None, "variance": None, "std": None, "range": None, "n_valid": len(scores)}

    return {
        "text_id": text_id,
        "ratings": ratings,
        "metrics": metrics,
    }
