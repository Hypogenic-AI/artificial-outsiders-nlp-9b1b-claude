"""Comprehensive analysis and visualization of all experiment results."""
import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, mannwhitneyu, pearsonr, kruskal
from scipy.stats import bootstrap

from config import RESULTS_DIR, PLOTS_DIR

plt.style.use("seaborn-v0_8-paper")
sns.set_palette("colorblind")
os.makedirs(PLOTS_DIR, exist_ok=True)


def load_results(path):
    with open(path) as f:
        return json.load(f)


# ============================================================
# EXPERIMENT 1 ANALYSIS
# ============================================================
def analyze_experiment1():
    """Analyze multi-LLM interestingness ratings from UltraFeedback."""
    print("=" * 60)
    print("EXPERIMENT 1 ANALYSIS: Multi-LLM Interestingness Rating")
    print("=" * 60)

    results = load_results(f"{RESULTS_DIR}/exp1_results.json")
    valid = [r for r in results if r["metrics"]["variance"] is not None]
    print(f"Valid results: {len(valid)}/{len(results)}")

    # Build DataFrame
    rows = []
    for r in valid:
        row = {
            "text_id": r["text_id"],
            "mean_score": r["metrics"]["mean_score"],
            "variance": r["metrics"]["variance"],
            "std": r["metrics"]["std"],
            "range": r["metrics"]["range"],
            "source_model": r["metadata"]["source_model"],
            "uf_overall_score": r["metadata"]["uf_overall_score"],
        }
        for model, rating in r["ratings"].items():
            if rating["score"] is not None:
                row[f"score_{model}"] = rating["score"]
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"\nDataFrame shape: {df.shape}")

    # 1. Distribution of inter-LLM agreement
    print("\n--- Inter-LLM Agreement Distribution ---")
    print(df[["variance", "std", "range", "mean_score"]].describe())

    # 2. Correlation between models
    score_cols = [c for c in df.columns if c.startswith("score_")]
    if len(score_cols) >= 2:
        print("\n--- Inter-model correlations ---")
        for i, c1 in enumerate(score_cols):
            for c2 in score_cols[i+1:]:
                valid_mask = df[c1].notna() & df[c2].notna()
                if valid_mask.sum() > 10:
                    rho, p = spearmanr(df.loc[valid_mask, c1], df.loc[valid_mask, c2])
                    print(f"  {c1} vs {c2}: Spearman rho={rho:.3f}, p={p:.4f}")

    # 3. Quartile analysis (use rank-based splitting for tied values)
    df["agreement_quartile"] = pd.qcut(df["variance"].rank(method="first"), 4, labels=["Q1_low_var", "Q2", "Q3", "Q4_high_var"])
    print("\n--- Mean score by agreement quartile ---")
    print(df.groupby("agreement_quartile")[["mean_score", "variance"]].agg(["mean", "std", "count"]))

    # 4. Relationship with UltraFeedback original scores
    valid_uf = df[df["uf_overall_score"].notna()]
    if len(valid_uf) > 10:
        rho, p = spearmanr(valid_uf["variance"], valid_uf["uf_overall_score"])
        print(f"\nLLM disagreement vs UF overall score: rho={rho:.3f}, p={p:.4f}")

    # ---- PLOTS ----

    # Plot 1: Distribution of variance
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].hist(df["variance"], bins=30, edgecolor="black", alpha=0.7)
    axes[0].set_xlabel("Inter-LLM Rating Variance")
    axes[0].set_ylabel("Count")
    axes[0].set_title("Distribution of Inter-LLM Disagreement")

    # Plot 2: Heatmap of model scores
    if len(score_cols) >= 2:
        score_df = df[score_cols].dropna()
        corr = score_df.corr(method="spearman")
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlBu_r", ax=axes[1],
                    xticklabels=[c.replace("score_", "") for c in score_cols],
                    yticklabels=[c.replace("score_", "") for c in score_cols])
        axes[1].set_title("Inter-Model Rating Correlation")

    # Plot 3: Variance vs mean score
    axes[2].scatter(df["mean_score"], df["variance"], alpha=0.4, s=20)
    axes[2].set_xlabel("Mean Interestingness Score")
    axes[2].set_ylabel("Inter-LLM Variance")
    axes[2].set_title("Mean Score vs. Disagreement")

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/exp1_overview.png", dpi=150, bbox_inches="tight")
    plt.close()

    # Plot 4: Score distributions per model
    fig, ax = plt.subplots(figsize=(8, 5))
    for col in score_cols:
        valid_scores = df[col].dropna()
        ax.hist(valid_scores, bins=range(1, 12), alpha=0.4, label=col.replace("score_", ""), edgecolor="black")
    ax.set_xlabel("Interestingness Score")
    ax.set_ylabel("Count")
    ax.set_title("Score Distribution by Model")
    ax.legend()
    plt.savefig(f"{PLOTS_DIR}/exp1_score_distributions.png", dpi=150, bbox_inches="tight")
    plt.close()

    return df


# ============================================================
# EXPERIMENT 2 ANALYSIS
# ============================================================
def analyze_experiment2():
    """Analyze MT-Bench human-LLM disagreement results."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 2 ANALYSIS: MT-Bench Disagreement")
    print("=" * 60)

    data = load_results(f"{RESULTS_DIR}/exp2_results.json")
    disagree_results = data["disagreement_results"]
    agree_results = data["agreement_results"]

    print(f"Disagreement cases rated: {len(disagree_results)}")
    print(f"Agreement cases rated: {len(agree_results)}")

    # For disagreement cases: compare interestingness of human-preferred vs GPT4-preferred
    human_pref_scores = []  # Interestingness scores for human-preferred responses
    gpt4_pref_scores = []   # Interestingness scores for GPT-4-preferred responses
    human_pref_variances = []
    gpt4_pref_variances = []

    for case in disagree_results:
        hw = case["human_winner"]
        gw = case["gpt4_winner"]

        ra = case["rating_a"]
        rb = case["rating_b"]

        # Determine which response human and GPT-4 preferred
        if hw == "model_a" and ra["metrics"]["mean_score"] is not None:
            human_pref_scores.append(ra["metrics"]["mean_score"])
            human_pref_variances.append(ra["metrics"]["variance"])
        elif hw == "model_b" and rb["metrics"]["mean_score"] is not None:
            human_pref_scores.append(rb["metrics"]["mean_score"])
            human_pref_variances.append(rb["metrics"]["variance"])

        if gw == "model_a" and ra["metrics"]["mean_score"] is not None:
            gpt4_pref_scores.append(ra["metrics"]["mean_score"])
            gpt4_pref_variances.append(ra["metrics"]["variance"])
        elif gw == "model_b" and rb["metrics"]["mean_score"] is not None:
            gpt4_pref_scores.append(rb["metrics"]["mean_score"])
            gpt4_pref_variances.append(rb["metrics"]["variance"])

    print(f"\nHuman-preferred responses: {len(human_pref_scores)}")
    print(f"GPT4-preferred responses: {len(gpt4_pref_scores)}")

    if human_pref_scores and gpt4_pref_scores:
        print(f"\nMean interestingness (human-pref): {np.mean(human_pref_scores):.2f} ± {np.std(human_pref_scores):.2f}")
        print(f"Mean interestingness (gpt4-pref): {np.mean(gpt4_pref_scores):.2f} ± {np.std(gpt4_pref_scores):.2f}")

        stat, p = mannwhitneyu(human_pref_scores, gpt4_pref_scores, alternative="two-sided")
        print(f"Mann-Whitney U: stat={stat:.1f}, p={p:.4f}")

        # Effect size (rank-biserial)
        n1, n2 = len(human_pref_scores), len(gpt4_pref_scores)
        effect = 1 - (2 * stat) / (n1 * n2)
        print(f"Rank-biserial effect size: r={effect:.3f}")

        # Variance comparison (are human-preferred responses more "outsider"?)
        if human_pref_variances and gpt4_pref_variances:
            print(f"\nMean LLM variance (human-pref): {np.mean(human_pref_variances):.2f}")
            print(f"Mean LLM variance (gpt4-pref): {np.mean(gpt4_pref_variances):.2f}")
            stat2, p2 = mannwhitneyu(human_pref_variances, gpt4_pref_variances, alternative="greater")
            print(f"Variance comparison (human > gpt4): U={stat2:.1f}, p={p2:.4f}")

    # ---- PLOTS ----
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Interestingness comparison
    if human_pref_scores and gpt4_pref_scores:
        data_plot = pd.DataFrame({
            "Interestingness": human_pref_scores + gpt4_pref_scores,
            "Preferred By": ["Human"] * len(human_pref_scores) + ["GPT-4"] * len(gpt4_pref_scores),
        })
        sns.boxplot(data=data_plot, x="Preferred By", y="Interestingness", ax=axes[0])
        axes[0].set_title("Interestingness: Human-Preferred vs GPT-4-Preferred\n(Disagreement Cases)")

    # Plot 2: Variance comparison
    if human_pref_variances and gpt4_pref_variances:
        data_var = pd.DataFrame({
            "LLM Rating Variance": human_pref_variances + gpt4_pref_variances,
            "Preferred By": ["Human"] * len(human_pref_variances) + ["GPT-4"] * len(gpt4_pref_variances),
        })
        sns.boxplot(data=data_var, x="Preferred By", y="LLM Rating Variance", ax=axes[1])
        axes[1].set_title("LLM Disagreement: Human-Preferred vs GPT-4-Preferred")

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/exp2_disagreement.png", dpi=150, bbox_inches="tight")
    plt.close()

    return {
        "human_pref_scores": human_pref_scores,
        "gpt4_pref_scores": gpt4_pref_scores,
        "human_pref_variances": human_pref_variances,
        "gpt4_pref_variances": gpt4_pref_variances,
    }


# ============================================================
# EXPERIMENT 3 ANALYSIS
# ============================================================
def analyze_experiment3():
    """Analyze HelpSteer2 cross-validation results."""
    print("\n" + "=" * 60)
    print("EXPERIMENT 3 ANALYSIS: HelpSteer2 Cross-Validation")
    print("=" * 60)

    results = load_results(f"{RESULTS_DIR}/exp3_results.json")
    valid = [r for r in results if r["metrics"]["variance"] is not None]
    print(f"Valid results: {len(valid)}/{len(results)}")

    rows = []
    for r in valid:
        row = {
            "text_id": r["text_id"],
            "llm_mean_score": r["metrics"]["mean_score"],
            "llm_variance": r["metrics"]["variance"],
            "llm_std": r["metrics"]["std"],
            "llm_range": r["metrics"]["range"],
            "human_helpfulness": r["human_ratings"]["helpfulness"],
            "human_correctness": r["human_ratings"]["correctness"],
            "human_coherence": r["human_ratings"]["coherence"],
            "human_complexity": r["human_ratings"]["complexity"],
            "human_verbosity": r["human_ratings"]["verbosity"],
        }
        for model, rating in r["ratings"].items():
            if rating["score"] is not None:
                row[f"score_{model}"] = rating["score"]
        rows.append(row)

    df = pd.DataFrame(rows)
    print(f"DataFrame shape: {df.shape}")

    # Key correlations
    human_dims = ["human_helpfulness", "human_correctness", "human_coherence",
                  "human_complexity", "human_verbosity"]

    print("\n--- Correlations: LLM variance vs human dimensions ---")
    corr_results = {}
    for dim in human_dims:
        rho, p = spearmanr(df["llm_variance"], df[dim])
        print(f"  LLM variance vs {dim}: rho={rho:.3f}, p={p:.4f}")
        corr_results[dim] = {"rho": rho, "p": p}

    print("\n--- Correlations: LLM mean score vs human dimensions ---")
    for dim in human_dims:
        rho, p = spearmanr(df["llm_mean_score"], df[dim])
        print(f"  LLM mean score vs {dim}: rho={rho:.3f}, p={p:.4f}")

    # ---- PLOTS ----
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))

    # Row 1: LLM variance vs each human dimension
    for i, dim in enumerate(human_dims):
        ax = axes[i // 3][i % 3]
        ax.scatter(df["llm_variance"], df[dim], alpha=0.3, s=15)
        rho = corr_results.get(dim, {}).get("rho", 0)
        p = corr_results.get(dim, {}).get("p", 1)
        ax.set_xlabel("LLM Rating Variance")
        ax.set_ylabel(dim.replace("human_", "").title())
        ax.set_title(f"ρ={rho:.3f}, p={p:.4f}")

    # Row 2, Col 3: Correlation summary bar chart
    ax = axes[1][2]
    dims = [d.replace("human_", "") for d in human_dims]
    rhos = [corr_results[d]["rho"] for d in human_dims]
    colors = ["green" if r > 0 else "red" for r in rhos]
    ax.barh(dims, rhos, color=colors, alpha=0.7)
    ax.set_xlabel("Spearman ρ")
    ax.set_title("LLM Variance vs Human Ratings")
    ax.axvline(x=0, color="black", linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/exp3_helpsteer.png", dpi=150, bbox_inches="tight")
    plt.close()

    return df, corr_results


# ============================================================
# COMBINED ANALYSIS
# ============================================================
def combined_summary():
    """Generate combined summary across all experiments."""
    print("\n" + "=" * 60)
    print("COMBINED SUMMARY")
    print("=" * 60)

    summary = {}

    # Exp 1
    try:
        df1 = analyze_experiment1()
        summary["exp1"] = {
            "n_samples": len(df1),
            "mean_variance": float(df1["variance"].mean()),
            "median_variance": float(df1["variance"].median()),
        }
    except Exception as e:
        print(f"Exp 1 analysis failed: {e}")

    # Exp 2
    try:
        exp2 = analyze_experiment2()
        summary["exp2"] = {
            "n_disagreements": len(exp2["human_pref_scores"]),
            "human_pref_mean": float(np.mean(exp2["human_pref_scores"])) if exp2["human_pref_scores"] else None,
            "gpt4_pref_mean": float(np.mean(exp2["gpt4_pref_scores"])) if exp2["gpt4_pref_scores"] else None,
        }
    except Exception as e:
        print(f"Exp 2 analysis failed: {e}")

    # Exp 3
    try:
        df3, corrs = analyze_experiment3()
        summary["exp3"] = {
            "n_samples": len(df3),
            "variance_complexity_rho": corrs["human_complexity"]["rho"],
            "variance_complexity_p": corrs["human_complexity"]["p"],
        }
    except Exception as e:
        print(f"Exp 3 analysis failed: {e}")

    with open(f"{RESULTS_DIR}/analysis_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nSaved summary to results/analysis_summary.json")

    return summary


if __name__ == "__main__":
    summary = combined_summary()
