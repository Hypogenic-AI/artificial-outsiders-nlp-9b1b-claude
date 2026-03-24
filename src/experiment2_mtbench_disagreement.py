"""Experiment 2: MT-Bench Human-LLM Disagreement Analysis.

Analyze MT-Bench data where human and GPT-4 judges disagree on winners.
For disagreement cases, rate both responses with multi-LLM panel and test
if human-preferred responses are "outsiders" by LLM consensus standards.
"""
import json
import os
import ast
import random
import numpy as np
from tqdm import tqdm
from datasets import load_from_disk
from config import SEED, RESULTS_DIR, DATA_DIR
from llm_rater import rate_text_all_models

random.seed(SEED)
np.random.seed(SEED)

MAX_DISAGREEMENTS_TO_RATE = 80  # Rate this many disagreement pairs


def load_mtbench_judgments():
    """Load and align human and GPT-4 judgments from MT-Bench."""
    ds = load_from_disk(f"{DATA_DIR}/mt_bench/full")
    human = ds["human"]
    gpt4 = ds["gpt4_pair"]

    print(f"Human judgments: {len(human)}")
    print(f"GPT-4 judgments: {len(gpt4)}")

    # Index GPT-4 judgments by (question_id, model_a, model_b)
    gpt4_idx = {}
    for i in range(len(gpt4)):
        row = gpt4[i]
        key = (str(row["question_id"]), row["model_a"], row["model_b"])
        gpt4_idx[key] = row

    # Find matching pairs where human and GPT-4 disagree
    agreements = []
    disagreements = []
    human_only = 0

    for i in range(len(human)):
        hrow = human[i]
        key = (str(hrow["question_id"]), hrow["model_a"], hrow["model_b"])
        # Also try reversed order
        key_rev = (str(hrow["question_id"]), hrow["model_b"], hrow["model_a"])

        gpt4_row = gpt4_idx.get(key) or gpt4_idx.get(key_rev)
        if gpt4_row is None:
            human_only += 1
            continue

        h_winner = hrow["winner"]
        g_winner = gpt4_row["winner"]

        # Normalize winner labels
        match = {
            "question_id": hrow["question_id"],
            "model_a": hrow["model_a"],
            "model_b": hrow["model_b"],
            "human_winner": h_winner,
            "gpt4_winner": g_winner,
            "conversation_a": hrow["conversation_a"],
            "conversation_b": hrow["conversation_b"],
            "human_judge": hrow["judge"],
        }

        if h_winner == g_winner:
            agreements.append(match)
        else:
            disagreements.append(match)

    print(f"Agreements: {len(agreements)}")
    print(f"Disagreements: {len(disagreements)}")
    print(f"Human-only (no GPT-4 match): {human_only}")

    return agreements, disagreements


def extract_response_text(conversation):
    """Extract the assistant's response text from a conversation (list or string)."""
    # If already a list of dicts, use directly
    if isinstance(conversation, list):
        assistant_msgs = [m["content"] for m in conversation if m.get("role") == "assistant"]
        if assistant_msgs:
            return " ".join(assistant_msgs)[:3000]
        return " ".join(m.get("content", "") for m in conversation)[:3000]

    # If string, try parsing
    if isinstance(conversation, str):
        try:
            conv = ast.literal_eval(conversation)
            return extract_response_text(conv)
        except (ValueError, SyntaxError):
            pass
        try:
            conv = json.loads(conversation)
            return extract_response_text(conv)
        except (json.JSONDecodeError, TypeError):
            pass
        return conversation[:3000]

    return str(conversation)[:3000]


def run_experiment():
    """Run Experiment 2: MT-Bench disagreement analysis."""
    print("=" * 60)
    print("EXPERIMENT 2: MT-Bench Human-LLM Disagreement Analysis")
    print("=" * 60)

    # Step 1: Load and find disagreements
    print("\n--- Step 1: Loading MT-Bench judgments ---")
    agreements, disagreements = load_mtbench_judgments()

    # Save disagreement metadata
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # Step 2: Sample disagreements and rate with multi-LLM panel
    print(f"\n--- Step 2: Rating {MAX_DISAGREEMENTS_TO_RATE} disagreement pairs ---")
    to_rate = random.sample(disagreements, min(MAX_DISAGREEMENTS_TO_RATE, len(disagreements)))

    results = []
    for i, case in enumerate(tqdm(to_rate, desc="Rating MT-Bench disagreements")):
        text_a = extract_response_text(case["conversation_a"])
        text_b = extract_response_text(case["conversation_b"])

        # Rate both responses
        rating_a = rate_text_all_models(text_a, f"mt_{i:04d}_a")
        rating_b = rate_text_all_models(text_b, f"mt_{i:04d}_b")

        result = {
            "question_id": case["question_id"],
            "model_a": case["model_a"],
            "model_b": case["model_b"],
            "human_winner": case["human_winner"],
            "gpt4_winner": case["gpt4_winner"],
            "human_judge": case["human_judge"],
            "rating_a": rating_a,
            "rating_b": rating_b,
        }
        results.append(result)

        # Save incrementally
        if (i + 1) % 20 == 0:
            with open(f"{RESULTS_DIR}/exp2_results_partial.json", "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"  Saved {i+1}/{len(to_rate)} results")

    # Also rate a sample of agreements for comparison
    print(f"\n--- Step 2b: Rating {min(40, len(agreements))} agreement pairs for comparison ---")
    agree_sample = random.sample(agreements, min(40, len(agreements)))
    agree_results = []
    for i, case in enumerate(tqdm(agree_sample, desc="Rating MT-Bench agreements")):
        text_a = extract_response_text(case["conversation_a"])
        text_b = extract_response_text(case["conversation_b"])

        rating_a = rate_text_all_models(text_a, f"mt_agree_{i:04d}_a")
        rating_b = rate_text_all_models(text_b, f"mt_agree_{i:04d}_b")

        agree_results.append({
            "question_id": case["question_id"],
            "model_a": case["model_a"],
            "model_b": case["model_b"],
            "winner": case["human_winner"],  # Same as gpt4_winner
            "rating_a": rating_a,
            "rating_b": rating_b,
        })

    # Save final results
    final = {
        "disagreement_results": results,
        "agreement_results": agree_results,
        "summary": {
            "total_agreements": len(agreements),
            "total_disagreements": len(disagreements),
            "rated_disagreements": len(results),
            "rated_agreements": len(agree_results),
        },
    }
    with open(f"{RESULTS_DIR}/exp2_results.json", "w") as f:
        json.dump(final, f, indent=2, default=str)
    print(f"\nSaved results to {RESULTS_DIR}/exp2_results.json")

    return final


if __name__ == "__main__":
    results = run_experiment()
