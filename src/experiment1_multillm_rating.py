"""Experiment 1: Multi-LLM Interestingness Rating of UltraFeedback samples.

Sample 200 LLM-generated responses from UltraFeedback, have 3 diverse LLMs
rate each on interestingness, compute inter-LLM agreement metrics.
"""
import json
import os
import sys
import random
import numpy as np
from tqdm import tqdm
from datasets import load_from_disk
from config import SEED, RESULTS_DIR, DATA_DIR
from llm_rater import rate_text_all_models

random.seed(SEED)
np.random.seed(SEED)

SAMPLE_SIZE = 200  # Number of responses to rate


def sample_ultrafeedback_responses(n=SAMPLE_SIZE):
    """Sample diverse responses from UltraFeedback dataset.

    Stratifies by source model and score range to get diverse coverage.
    """
    ds = load_from_disk(f"{DATA_DIR}/ultrafeedback/full")["train"]
    print(f"UltraFeedback total rows: {len(ds)}")

    # Collect all individual responses with metadata
    all_responses = []
    for idx in range(len(ds)):
        row = ds[idx]
        instruction = row["instruction"]
        for comp in row["completions"]:
            if comp["response"] and len(comp["response"].strip()) > 50:
                all_responses.append({
                    "instruction": instruction,
                    "response": comp["response"],
                    "model": comp["model"],
                    "overall_score": comp["overall_score"],
                    "source": row["source"],
                    "uf_index": idx,
                })

    print(f"Total valid responses: {len(all_responses)}")

    # Stratified sampling: ensure diversity in quality scores
    # Bin by overall_score into low (1-3), medium (4-6), high (7-10)
    bins = {"low": [], "medium": [], "high": []}
    for r in all_responses:
        score = r["overall_score"]
        if score is not None:
            if score <= 3:
                bins["low"].append(r)
            elif score <= 6:
                bins["medium"].append(r)
            else:
                bins["high"].append(r)

    print(f"Score distribution: low={len(bins['low'])}, medium={len(bins['medium'])}, high={len(bins['high'])}")

    # Sample proportionally but ensure minimum from each bin
    samples = []
    per_bin = n // 3
    for bin_name, items in bins.items():
        k = min(per_bin, len(items))
        samples.extend(random.sample(items, k))

    # Fill remaining from all responses
    remaining = n - len(samples)
    if remaining > 0:
        used_indices = {(s["uf_index"], s["model"]) for s in samples}
        available = [r for r in all_responses if (r["uf_index"], r["model"]) not in used_indices]
        samples.extend(random.sample(available, min(remaining, len(available))))

    random.shuffle(samples)
    print(f"Sampled {len(samples)} responses")
    return samples[:n]


def run_experiment():
    """Run Experiment 1: Multi-LLM interestingness rating."""
    print("=" * 60)
    print("EXPERIMENT 1: Multi-LLM Interestingness Rating")
    print("=" * 60)

    # Step 1: Sample responses
    print("\n--- Step 1: Sampling UltraFeedback responses ---")
    samples = sample_ultrafeedback_responses()

    # Save samples for reproducibility
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/exp1_samples.json", "w") as f:
        json.dump(samples, f, indent=2, default=str)
    print(f"Saved {len(samples)} samples to {RESULTS_DIR}/exp1_samples.json")

    # Step 2: Rate each sample with all 3 LLMs
    print("\n--- Step 2: Rating with multi-LLM panel ---")
    results = []
    for i, sample in enumerate(tqdm(samples, desc="Rating samples")):
        text = sample["response"]
        text_id = f"uf_{i:04d}"

        rating_result = rate_text_all_models(text, text_id)
        rating_result["metadata"] = {
            "instruction": sample["instruction"][:500],
            "source_model": sample["model"],
            "uf_overall_score": sample["overall_score"],
            "source": sample["source"],
        }
        results.append(rating_result)

        # Save incrementally every 25 samples
        if (i + 1) % 25 == 0:
            with open(f"{RESULTS_DIR}/exp1_results_partial.json", "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"  Saved {i+1}/{len(samples)} results")

    # Save final results
    with open(f"{RESULTS_DIR}/exp1_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved final results to {RESULTS_DIR}/exp1_results.json")

    # Step 3: Summary statistics
    print("\n--- Step 3: Summary ---")
    valid_results = [r for r in results if r["metrics"]["variance"] is not None]
    variances = [r["metrics"]["variance"] for r in valid_results]
    means = [r["metrics"]["mean_score"] for r in valid_results]

    print(f"Valid results: {len(valid_results)}/{len(results)}")
    print(f"Variance: mean={np.mean(variances):.2f}, std={np.std(variances):.2f}")
    print(f"Mean score: mean={np.mean(means):.2f}, std={np.std(means):.2f}")

    return results


if __name__ == "__main__":
    results = run_experiment()
