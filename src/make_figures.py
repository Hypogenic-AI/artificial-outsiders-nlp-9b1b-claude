"""Generate all figures for the research report."""
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import spearmanr, mannwhitneyu
from config import RESULTS_DIR, PLOTS_DIR
import os

os.makedirs(PLOTS_DIR, exist_ok=True)
plt.style.use("seaborn-v0_8-paper")
sns.set_palette("colorblind")
plt.rcParams.update({"font.size": 11, "figure.dpi": 150})


def load(name):
    with open(f"{RESULTS_DIR}/{name}") as f:
        return json.load(f)


# ============================================================
# EXPERIMENT 1 FIGURES
# ============================================================
def fig_exp1():
    results = load("exp1_results.json")
    valid = [r for r in results if r["metrics"]["variance"] is not None]

    rows = []
    for r in valid:
        row = {
            "mean_score": r["metrics"]["mean_score"],
            "variance": r["metrics"]["variance"],
            "uf_score": r["metadata"]["uf_overall_score"],
        }
        for m, rating in r["ratings"].items():
            if rating["score"] is not None:
                row[f"score_{m}"] = rating["score"]
        rows.append(row)
    df = pd.DataFrame(rows)

    # Figure 1: 2x2 overview
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # 1a: Variance distribution
    axes[0, 0].hist(df["variance"], bins=25, edgecolor="black", alpha=0.7, color="steelblue")
    axes[0, 0].axvline(df["variance"].median(), color="red", linestyle="--", label=f"Median={df['variance'].median():.2f}")
    axes[0, 0].set_xlabel("Inter-LLM Rating Variance")
    axes[0, 0].set_ylabel("Count")
    axes[0, 0].set_title("(a) Distribution of Inter-LLM Disagreement")
    axes[0, 0].legend()

    # 1b: Score correlation heatmap
    score_cols = [c for c in df.columns if c.startswith("score_")]
    score_df = df[score_cols].dropna()
    corr = score_df.corr(method="spearman")
    labels = [c.replace("score_", "").upper() for c in score_cols]
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlBu_r", ax=axes[0, 1],
                xticklabels=labels, yticklabels=labels, vmin=0.5, vmax=1.0)
    axes[0, 1].set_title("(b) Inter-Model Rating Correlation (Spearman)")

    # 1c: Per-model score distributions
    for col in score_cols:
        vals = df[col].dropna()
        label = col.replace("score_", "").upper()
        axes[1, 0].hist(vals, bins=range(1, 12), alpha=0.4, label=label, edgecolor="black")
    axes[1, 0].set_xlabel("Interestingness Score (1-10)")
    axes[1, 0].set_ylabel("Count")
    axes[1, 0].set_title("(c) Score Distribution by Model")
    axes[1, 0].legend()

    # 1d: Variance vs mean score
    scatter = axes[1, 1].scatter(df["mean_score"], df["variance"], alpha=0.5, s=25,
                                  c=df["uf_score"], cmap="viridis", edgecolors="gray", linewidths=0.3)
    plt.colorbar(scatter, ax=axes[1, 1], label="UF Original Score")
    axes[1, 1].set_xlabel("Mean Interestingness Score (3-model)")
    axes[1, 1].set_ylabel("Inter-LLM Variance")
    axes[1, 1].set_title("(d) Mean Score vs. Disagreement")

    plt.suptitle("Experiment 1: Multi-LLM Interestingness Ratings on UltraFeedback", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/fig1_exp1_overview.png", bbox_inches="tight")
    plt.close()

    # Figure 2: Median split comparison
    fig, axes = plt.subplots(1, 2, figsize=(10, 5))
    median_var = df["variance"].median()
    df["group"] = np.where(df["variance"] <= median_var, "Low Disagreement", "High Disagreement")

    sns.boxplot(data=df, x="group", y="mean_score", ax=axes[0], palette=["#2ecc71", "#e74c3c"])
    low = df[df["group"] == "Low Disagreement"]["mean_score"]
    high = df[df["group"] == "High Disagreement"]["mean_score"]
    stat, p = mannwhitneyu(high, low, alternative="two-sided")
    axes[0].set_title(f"Mean Interestingness by Disagreement Group\n(Mann-Whitney p={p:.2e})")
    axes[0].set_ylabel("Mean Interestingness Score")

    sns.boxplot(data=df, x="group", y="uf_score", ax=axes[1], palette=["#2ecc71", "#e74c3c"])
    axes[1].set_title("UltraFeedback Quality Score by Disagreement Group")
    axes[1].set_ylabel("UF Original Quality Score")

    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/fig2_exp1_median_split.png", bbox_inches="tight")
    plt.close()

    print("Exp1 figures saved")


# ============================================================
# EXPERIMENT 3 FIGURES
# ============================================================
def fig_exp3():
    results = load("exp3_results.json")
    valid = [r for r in results if r["metrics"]["variance"] is not None]

    rows = []
    for r in valid:
        row = {
            "llm_mean": r["metrics"]["mean_score"],
            "llm_var": r["metrics"]["variance"],
        }
        for dim in ["helpfulness", "correctness", "coherence", "complexity", "verbosity"]:
            row[f"h_{dim}"] = r["human_ratings"][dim]
        rows.append(row)
    df = pd.DataFrame(rows)

    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    dims = ["h_helpfulness", "h_correctness", "h_coherence", "h_complexity", "h_verbosity"]

    for i, dim in enumerate(dims):
        ax = axes[i // 3][i % 3]
        ax.scatter(df["llm_var"], df[dim], alpha=0.3, s=15)
        rho, p = spearmanr(df["llm_var"], df[dim])
        # Add regression line
        z = np.polyfit(df["llm_var"], df[dim], 1)
        x_line = np.linspace(df["llm_var"].min(), df["llm_var"].max(), 50)
        ax.plot(x_line, np.polyval(z, x_line), "r--", alpha=0.7)
        ax.set_xlabel("LLM Rating Variance")
        ax.set_ylabel(dim.replace("h_", "Human ").title())
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        ax.set_title(f"ρ={rho:.3f} ({sig})")

    # Summary bar chart
    ax = axes[1][2]
    rhos = []
    ps = []
    for dim in dims:
        rho, p = spearmanr(df["llm_var"], df[dim])
        rhos.append(rho)
        ps.append(p)
    labels = [d.replace("h_", "") for d in dims]
    colors = ["#2ecc71" if p < 0.05 else "#95a5a6" for p in ps]
    bars = ax.barh(labels, rhos, color=colors, alpha=0.8, edgecolor="black")
    ax.axvline(x=0, color="black", linestyle="-", alpha=0.5)
    ax.set_xlabel("Spearman ρ (LLM Variance vs Human Rating)")
    ax.set_title("Correlation Summary\n(green = p < 0.05)")

    plt.suptitle("Experiment 3: LLM Disagreement vs Human Ratings (HelpSteer2)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/fig3_exp3_helpsteer.png", bbox_inches="tight")
    plt.close()

    # Also: LLM mean score vs human dims
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for i, dim in enumerate(["h_complexity", "h_helpfulness", "h_verbosity"]):
        ax = axes[i]
        ax.scatter(df["llm_mean"], df[dim], alpha=0.3, s=15)
        rho, p = spearmanr(df["llm_mean"], df[dim])
        z = np.polyfit(df["llm_mean"], df[dim], 1)
        x_line = np.linspace(df["llm_mean"].min(), df["llm_mean"].max(), 50)
        ax.plot(x_line, np.polyval(z, x_line), "r--", alpha=0.7)
        ax.set_xlabel("LLM Mean Interestingness")
        ax.set_ylabel(dim.replace("h_", "Human ").title())
        sig = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
        ax.set_title(f"ρ={rho:.3f} ({sig})")

    plt.suptitle("LLM Consensus Score vs Human Ratings", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/fig4_exp3_consensus.png", bbox_inches="tight")
    plt.close()

    print("Exp3 figures saved")


# ============================================================
# EXPERIMENT 2 FIGURES
# ============================================================
def fig_exp2():
    try:
        data = load("exp2_results.json")
    except FileNotFoundError:
        print("Exp2 results not yet available")
        return

    disagree = data["disagreement_results"]
    agree = data["agreement_results"]

    # Extract scores
    human_pref_scores = []
    gpt4_pref_scores = []
    human_pref_vars = []
    gpt4_pref_vars = []

    for case in disagree:
        hw = case["human_winner"]
        gw = case["gpt4_winner"]
        ra, rb = case["rating_a"], case["rating_b"]

        if hw == "model_a" and ra["metrics"]["mean_score"] is not None:
            human_pref_scores.append(ra["metrics"]["mean_score"])
            human_pref_vars.append(ra["metrics"]["variance"])
        elif hw == "model_b" and rb["metrics"]["mean_score"] is not None:
            human_pref_scores.append(rb["metrics"]["mean_score"])
            human_pref_vars.append(rb["metrics"]["variance"])

        if gw == "model_a" and ra["metrics"]["mean_score"] is not None:
            gpt4_pref_scores.append(ra["metrics"]["mean_score"])
            gpt4_pref_vars.append(ra["metrics"]["variance"])
        elif gw == "model_b" and rb["metrics"]["mean_score"] is not None:
            gpt4_pref_scores.append(rb["metrics"]["mean_score"])
            gpt4_pref_vars.append(rb["metrics"]["variance"])

    if not human_pref_scores or not gpt4_pref_scores:
        print("No valid Exp2 data")
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # 2a: Interestingness comparison
    plot_data = pd.DataFrame({
        "Score": human_pref_scores + gpt4_pref_scores,
        "Preferred By": ["Human"] * len(human_pref_scores) + ["GPT-4"] * len(gpt4_pref_scores),
    })
    sns.boxplot(data=plot_data, x="Preferred By", y="Score", ax=axes[0], palette=["#3498db", "#e74c3c"])
    stat, p = mannwhitneyu(human_pref_scores, gpt4_pref_scores, alternative="two-sided")
    axes[0].set_title(f"Interestingness Rating\n(Mann-Whitney p={p:.4f})")
    axes[0].set_ylabel("Mean Interestingness Score (3 LLMs)")

    # 2b: Variance comparison
    var_data = pd.DataFrame({
        "Variance": human_pref_vars + gpt4_pref_vars,
        "Preferred By": ["Human"] * len(human_pref_vars) + ["GPT-4"] * len(gpt4_pref_vars),
    })
    sns.boxplot(data=var_data, x="Preferred By", y="Variance", ax=axes[1], palette=["#3498db", "#e74c3c"])
    stat2, p2 = mannwhitneyu(human_pref_vars, gpt4_pref_vars, alternative="two-sided")
    axes[1].set_title(f"LLM Rating Variance\n(Mann-Whitney p={p2:.4f})")
    axes[1].set_ylabel("Inter-LLM Variance")

    # 2c: Distribution comparison
    axes[2].hist(human_pref_scores, bins=15, alpha=0.5, label="Human-preferred", edgecolor="black")
    axes[2].hist(gpt4_pref_scores, bins=15, alpha=0.5, label="GPT-4-preferred", edgecolor="black")
    axes[2].set_xlabel("Mean Interestingness Score")
    axes[2].set_ylabel("Count")
    axes[2].set_title("Score Distributions")
    axes[2].legend()

    plt.suptitle("Experiment 2: Human vs GPT-4 Preference Disagreement (MT-Bench)",
                 fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{PLOTS_DIR}/fig5_exp2_disagreement.png", bbox_inches="tight")
    plt.close()

    print(f"Exp2 figures saved (human_n={len(human_pref_scores)}, gpt4_n={len(gpt4_pref_scores)})")
    print(f"  Human-pref mean: {np.mean(human_pref_scores):.2f} ± {np.std(human_pref_scores):.2f}")
    print(f"  GPT4-pref mean: {np.mean(gpt4_pref_scores):.2f} ± {np.std(gpt4_pref_scores):.2f}")


if __name__ == "__main__":
    fig_exp1()
    fig_exp3()
    fig_exp2()
    print(f"\nAll figures saved to {PLOTS_DIR}/")
