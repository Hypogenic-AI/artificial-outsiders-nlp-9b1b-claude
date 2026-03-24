"""Experiment 3: HelpSteer2 Cross-Validation.

Use HelpSteer2's human multi-dimensional ratings (helpfulness, correctness,
coherence, complexity, verbosity) to validate whether LLM-rated "outsider"
documents correlate with human-rated complexity/engagement.
"""
import json
import os
import random
import numpy as np
from tqdm import tqdm
from datasets import load_from_disk
from config import SEED, RESULTS_DIR, DATA_DIR
from llm_rater import rate_text_all_models

random.seed(SEED)
np.random.seed(SEED)

SAMPLE_SIZE = 200


def sample_helpsteer_responses(n=SAMPLE_SIZE):
    """Sample responses from HelpSteer2 with their human ratings."""
    ds = load_from_disk(f"{DATA_DIR}/helpsteer2/full")["train"]
    print(f"HelpSteer2 total rows: {len(ds)}")

    # Collect responses with human ratings
    all_responses = []
    for idx in range(len(ds)):
        row = ds[idx]
        if row["response"] and len(row["response"].strip()) > 50:
            all_responses.append({
                "prompt": row["prompt"],
                "response": row["response"],
                "human_helpfulness": row["helpfulness"],
                "human_correctness": row["correctness"],
                "human_coherence": row["coherence"],
                "human_complexity": row["complexity"],
                "human_verbosity": row["verbosity"],
                "hs_index": idx,
            })

    print(f"Valid responses: {len(all_responses)}")

    # Stratify by complexity (our proxy for "interestingness")
    bins = {"low": [], "medium": [], "high": []}
    for r in all_responses:
        c = r["human_complexity"]
        if c <= 1:
            bins["low"].append(r)
        elif c <= 2:
            bins["medium"].append(r)
        else:
            bins["high"].append(r)

    print(f"Complexity distribution: low={len(bins['low'])}, medium={len(bins['medium'])}, high={len(bins['high'])}")

    # Sample ensuring complexity diversity
    samples = []
    per_bin = n // 3
    for bin_name, items in bins.items():
        k = min(per_bin, len(items))
        samples.extend(random.sample(items, k))

    remaining = n - len(samples)
    if remaining > 0:
        used = {s["hs_index"] for s in samples}
        available = [r for r in all_responses if r["hs_index"] not in used]
        samples.extend(random.sample(available, min(remaining, len(available))))

    random.shuffle(samples)
    return samples[:n]


def run_experiment():
    """Run Experiment 3: HelpSteer2 cross-validation."""
    print("=" * 60)
    print("EXPERIMENT 3: HelpSteer2 Cross-Validation")
    print("=" * 60)

    # Step 1: Sample responses
    print("\n--- Step 1: Sampling HelpSteer2 responses ---")
    samples = sample_helpsteer_responses()

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(f"{RESULTS_DIR}/exp3_samples.json", "w") as f:
        json.dump(samples, f, indent=2, default=str)

    # Step 2: Rate with multi-LLM panel
    print(f"\n--- Step 2: Rating {len(samples)} samples with multi-LLM panel ---")
    results = []
    for i, sample in enumerate(tqdm(samples, desc="Rating HelpSteer2 samples")):
        text = sample["response"]
        text_id = f"hs_{i:04d}"

        rating_result = rate_text_all_models(text, text_id)
        rating_result["human_ratings"] = {
            "helpfulness": sample["human_helpfulness"],
            "correctness": sample["human_correctness"],
            "coherence": sample["human_coherence"],
            "complexity": sample["human_complexity"],
            "verbosity": sample["human_verbosity"],
        }
        rating_result["metadata"] = {
            "prompt": sample["prompt"][:500],
        }
        results.append(rating_result)

        # Save incrementally
        if (i + 1) % 25 == 0:
            with open(f"{RESULTS_DIR}/exp3_results_partial.json", "w") as f:
                json.dump(results, f, indent=2, default=str)
            print(f"  Saved {i+1}/{len(samples)} results")

    # Save final results
    with open(f"{RESULTS_DIR}/exp3_results.json", "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nSaved results to {RESULTS_DIR}/exp3_results.json")

    # Quick summary
    print("\n--- Summary ---")
    valid = [r for r in results if r["metrics"]["variance"] is not None]
    if valid:
        variances = [r["metrics"]["variance"] for r in valid]
        complexities = [r["human_ratings"]["complexity"] for r in valid]
        from scipy.stats import spearmanr
        rho, p = spearmanr(variances, complexities)
        print(f"Spearman correlation (LLM variance vs human complexity): rho={rho:.3f}, p={p:.4f}")

    return results


if __name__ == "__main__":
    results = run_experiment()
