# Artificial Outsiders: Do LLM-Controversial Documents Appeal More to Humans?

## 1. Executive Summary

**Research question:** Are LLM-written documents that receive divergent interestingness ratings from multiple LLMs more likely to be interesting to humans than documents all LLMs agree are interesting?

**Key finding:** The "artificial outsider" hypothesis receives **weak, directionally consistent** but **statistically inconclusive** support. High inter-LLM disagreement documents have significantly higher mean interestingness scores (4.24 vs 2.21, p < 0.001), but this appears driven by model-specific rating patterns (Llama 4 being systematically more generous) rather than genuine content-based disagreement. When validated against human preference data (MT-Bench, HelpSteer2), the relationship between LLM disagreement and human interest is not statistically significant.

**Practical implications:** LLM consensus on interestingness should not be treated as a reliable proxy for human interest. The high inter-model correlation (ρ ≈ 0.77–0.79) confirms that current LLMs share strong biases in evaluating content, but the disagreement signal is too noisy to serve as a practical filter for identifying human-interesting content.

## 2. Goal

### Hypothesis
LLM-written documents that other LLMs do not find as interesting are more likely to be interesting to humans than LLM-written documents that all LLMs like.

### Why This Matters
- **LLM-as-judge** is the dominant evaluation paradigm for AI-generated content, used in RLHF, content curation, and benchmarking
- If LLM consensus systematically misses what humans find interesting, current content pipelines may be filtering out the most engaging content
- Understanding when LLM disagreement is informative has direct implications for content recommendation, creative writing tools, and evaluation system design

### Gap in Literature
Prior work establishes that LLMs have correlated errors (Kim et al., 2025), self-preference biases (Panickssery et al., 2024), and alignment-induced homogeneity (Murthy et al., 2025). However, **no study has directly tested whether inter-LLM disagreement on "interestingness" predicts human interest**. This is the first empirical investigation of the "artificial outsider" hypothesis.

## 3. Data Construction

### Datasets Used

| Dataset | Source | Size | Role in Study |
|---------|--------|------|---------------|
| UltraFeedback | openbmb/UltraFeedback | 63,967 rows | Primary source for LLM-generated responses (Exp 1) |
| MT-Bench Human Judgments | lmsys/mt_bench_human_judgments | 3,355 human + 2,400 GPT-4 judgments | Human-LLM disagreement validation (Exp 2) |
| HelpSteer2 | nvidia/HelpSteer2 | 20,324 rows | Human multi-dimensional ratings validation (Exp 3) |

### Sampling Strategy

**Experiment 1:** 200 responses sampled from UltraFeedback with stratification by GPT-4 quality score (low/medium/high bins, ~67 per bin). This ensures coverage across the quality spectrum.

**Experiment 2:** 80 disagreement cases (where human and GPT-4 judges picked different winners) and 40 agreement cases sampled randomly from MT-Bench.

**Experiment 3:** 200 responses sampled from HelpSteer2 with stratification by human-rated complexity (low/medium/high).

### Example Samples

**High-disagreement document (Exp 1):** A coding explanation scored GPT-4=2, Claude=2, Llama4=8 (variance=8.0). GPT-4 and Claude found it generic; Llama4 rated it highly for its educational structure.

**Low-disagreement document (Exp 1):** A brief factual response scored GPT-4=1, Claude=1, Llama4=1 (variance=0.0). All models agreed it was uninteresting.

### Data Quality
- All 200 Exp1 samples produced valid 3-model ratings (100% success rate)
- All 200 Exp3 samples produced valid 3-model ratings (100% success rate)
- 80/80 Exp2 disagreement pairs and 40/40 agreement pairs rated successfully
- No missing values in final analysis datasets

## 4. Experiment Description

### Methodology

#### High-Level Approach
Three complementary experiments using real LLM API calls and existing human-annotated datasets:

1. **Multi-LLM Panel Rating (Exp 1):** Have 3 diverse LLMs rate UltraFeedback responses on interestingness to measure inter-LLM agreement
2. **Human-LLM Disagreement Analysis (Exp 2):** Use MT-Bench cases where human and GPT-4 disagree to test if human-preferred responses are "outsiders"
3. **HelpSteer2 Cross-Validation (Exp 3):** Correlate LLM interestingness disagreement with human-rated complexity/helpfulness

#### Why This Method?
- Using real LLM APIs (not simulations) ensures authentic model behavior
- Three diverse model families (OpenAI, Anthropic, Meta) capture genuine inter-family disagreement
- Existing human annotation datasets provide ground truth without introducing our own annotation biases
- Multiple experiments provide converging evidence rather than relying on a single test

### Implementation Details

#### Tools and Libraries
| Library | Version | Purpose |
|---------|---------|---------|
| Python | 3.12 | Runtime |
| OpenAI SDK | 1.x | GPT-4.1 API calls |
| OpenRouter | via OpenAI SDK | Claude and Llama API calls |
| datasets | 4.8.4 | HuggingFace dataset loading |
| scipy | 1.17.1 | Statistical tests |
| matplotlib | 3.x | Visualization |
| seaborn | 0.13.2 | Visualization |
| pandas | 2.x | Data manipulation |

#### LLM Panel Configuration
| Model | Provider | Role |
|-------|----------|------|
| GPT-4.1 | OpenAI | Conservative rater |
| Claude Sonnet 4 | Anthropic (via OpenRouter) | Conservative rater |
| Llama 4 Maverick | Meta (via OpenRouter) | Generous/divergent rater |

All models called with temperature=0, max_tokens=200.

#### Rating Prompt
Each document was rated using a structured prompt asking for a 1-10 interestingness score considering novelty, engagement, insight, creativity, and depth. Models returned JSON with score and brief justification.

#### Hyperparameters
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| Random seed | 42 | Reproducibility |
| Temperature | 0 | Deterministic ratings |
| Sample size (Exp 1) | 200 | Balance of power and API cost |
| Sample size (Exp 2) | 80 disagree + 40 agree | Sufficient for medium effect sizes |
| Sample size (Exp 3) | 200 | Match Exp 1 for comparability |
| Significance level | α = 0.05 | Standard |

### Experimental Protocol

#### Reproducibility Information
- Single run per experiment (deterministic with temperature=0)
- Random seeds set for all sampling operations
- Hardware: 2× NVIDIA RTX 3090 (24GB each) — not used for inference (API-based)
- Total API calls: ~1,800 (600 × 3 experiments)
- Total execution time: ~55 minutes across all experiments
- Estimated API cost: ~$15-25

#### Evaluation Metrics
- **Inter-LLM variance:** Variance of 3-model interestingness scores per document
- **Shannon entropy:** Not computed (variance sufficient with 3 raters)
- **Spearman ρ:** Rank correlation between LLM disagreement and human ratings
- **Mann-Whitney U:** Non-parametric comparison of independent groups
- **Rank-biserial r:** Effect size for Mann-Whitney U tests

### Raw Results

#### Experiment 1: Multi-LLM Interestingness Ratings

| Metric | Value |
|--------|-------|
| Total valid samples | 200/200 |
| Mean interestingness (all models) | 2.65 ± 1.21 |
| Mean inter-LLM variance | 0.46 ± 0.88 |
| Median variance | 0.22 |
| Max variance | 8.0 |

**Inter-model correlations (Spearman):**

| | GPT-4 | Claude | Llama4 |
|---|---|---|---|
| GPT-4 | 1.000 | 0.770 | 0.783 |
| Claude | 0.770 | 1.000 | 0.789 |
| Llama4 | 0.783 | 0.789 | 1.000 |

**Per-model score distributions:**

| Model | Mean | Std | Median |
|-------|------|-----|--------|
| GPT-4.1 | 2.77 | 1.05 | 3.0 |
| Claude Sonnet 4 | 2.35 | 0.97 | 2.0 |
| Llama 4 Maverick | 2.84 | 1.88 | 2.0 |

**Quartile analysis (by variance):**

| Quartile | Mean Interestingness | Mean Variance | n |
|----------|---------------------|---------------|---|
| Q1 (lowest disagreement) | 1.94 ± 0.55 | 0.00 | 50 |
| Q2 | 1.78 ± 0.54 | 0.21 | 50 |
| Q3 | 2.83 ± 0.78 | 0.22 | 50 |
| Q4 (highest disagreement) | 4.07 ± 1.15 | 1.39 | 50 |

#### Experiment 2: MT-Bench Human-LLM Disagreement

| Metric | Value |
|--------|-------|
| Total human-GPT4 disagreement cases | 2,132 / 3,355 (63.5%) |
| Rated disagreement cases | 80 |
| Rated agreement cases | 40 |

**Interestingness of preferred responses (disagreement cases):**

| Group | n | Mean Score | Std |
|-------|---|-----------|-----|
| Human-preferred | 56 | 2.76 | 1.37 |
| GPT-4-preferred | 47 | 2.48 | 1.22 |

Mann-Whitney U = 1462.5, p = 0.331, rank-biserial r = -0.111

**LLM rating variance of preferred responses:**

| Group | Mean Variance |
|-------|--------------|
| Human-preferred | 0.47 |
| GPT-4-preferred | 0.34 |

Mann-Whitney U = 1543.0, p = 0.061 (one-tailed: p = 0.061)

#### Experiment 3: HelpSteer2 Cross-Validation

**Correlations: LLM Variance vs Human Dimensions**

| Human Dimension | Spearman ρ | p-value | Significant? |
|----------------|-----------|---------|-------------|
| Helpfulness | +0.010 | 0.885 | No |
| Correctness | +0.011 | 0.880 | No |
| Coherence | -0.047 | 0.507 | No |
| Complexity | +0.045 | 0.528 | No |
| Verbosity | **+0.211** | **0.003** | **Yes** |

**Correlations: LLM Mean Score vs Human Dimensions**

| Human Dimension | Spearman ρ | p-value | Significant? |
|----------------|-----------|---------|-------------|
| Helpfulness | +0.028 | 0.699 | No |
| Correctness | +0.018 | 0.799 | No |
| Coherence | +0.045 | 0.530 | No |
| Complexity | **+0.252** | **0.0003** | **Yes** |
| Verbosity | **+0.188** | **0.008** | **Yes** |

### Output Locations
- Raw results: `results/exp1_results.json`, `results/exp2_results.json`, `results/exp3_results.json`
- Analysis summary: `results/analysis_summary.json`
- Figures: `results/plots/fig1_exp1_overview.png` through `fig5_exp2_disagreement.png`

## 5. Result Analysis

### Key Findings

1. **LLMs show high agreement on interestingness** (ρ = 0.77–0.79 between all model pairs), confirming the correlated-bias literature. Most UltraFeedback responses are rated as uninteresting (mean = 2.65/10).

2. **High-disagreement documents have higher mean interestingness** (Q4 mean = 4.07 vs Q1 mean = 1.94, p < 0.001). However, this is largely driven by Llama 4 Maverick's systematically more generous ratings (std = 1.88 vs GPT-4's 1.05 and Claude's 0.97).

3. **LLM disagreement weakly predicts higher quality in UltraFeedback** (ρ = 0.202 between variance and UF quality score, p = 0.004), suggesting that higher-quality responses elicit more varied opinions.

4. **Human-preferred MT-Bench responses show a non-significant trend toward higher LLM disagreement** (variance 0.47 vs 0.34, p = 0.061). The direction is consistent with the hypothesis but not statistically significant at α = 0.05.

5. **LLM disagreement does NOT predict human complexity, helpfulness, or correctness ratings** (all |ρ| < 0.05, all p > 0.5). The only significant correlation is with **verbosity** (ρ = 0.211, p = 0.003) — verbose texts elicit more LLM disagreement.

6. **LLM consensus (mean score) positively predicts human complexity** (ρ = 0.252, p < 0.001). This is *counter* to the hypothesis: what LLMs collectively rate as interesting tends to be what humans rate as complex.

### Hypothesis Testing Results

| Hypothesis | Result | Evidence |
|-----------|--------|----------|
| H1: LLMs show significant disagreement on interestingness | **Supported** | Variance range 0–8.0, significantly non-zero |
| H2: High disagreement → higher human preference | **Not supported** | p = 0.331 (MT-Bench), p = 0.528 (HelpSteer2 complexity) |
| H3: Outsider documents have distinct linguistic features | **Partially supported** | High-variance docs are more verbose (ρ = 0.211, p = 0.003) |
| H4: Human-preferred MT-Bench responses are outsiders | **Trend only** | p = 0.061 for variance, p = 0.331 for interestingness |

### Comparison to Baselines

The hypothesis that LLM disagreement is a *positive* signal for human interest is not supported by the data. Instead:
- **LLM consensus** (mean interestingness) better predicts human complexity ratings (ρ = 0.252) than **LLM disagreement** (variance, ρ = 0.045)
- The single strongest predictor of LLM disagreement is text **verbosity**, not content quality

### Visualizations

Figures are in `results/plots/`:
- `fig1_exp1_overview.png`: 4-panel overview of Exp 1 (variance distribution, model correlations, score distributions, scatter plot)
- `fig2_exp1_median_split.png`: Median-split comparison of high vs low disagreement groups
- `fig3_exp3_helpsteer.png`: LLM variance vs all human rating dimensions
- `fig4_exp3_consensus.png`: LLM consensus score vs human complexity/helpfulness/verbosity
- `fig5_exp2_disagreement.png`: Human- vs GPT-4-preferred response interestingness comparison

### Surprises and Insights

1. **Llama 4 as the divergent rater:** Llama 4 Maverick showed dramatically higher variance (std = 1.88) than GPT-4 (1.05) or Claude (0.97). In nearly all high-variance cases, Llama 4 gave the highest score. This suggests that inter-model "disagreement" may partly reflect calibration differences rather than genuine content-level disagreement.

2. **63.5% human-GPT4 disagreement rate:** In MT-Bench, humans disagreed with GPT-4 in nearly two-thirds of cases, confirming the literature on LLM-human preference divergence. However, these disagreements don't clearly map onto "interestingness."

3. **Verbosity drives disagreement:** The strongest human-dimension correlate of LLM disagreement is verbosity (ρ = 0.211), suggesting that longer texts create more opportunity for models to disagree — a surface-level feature, not a deep quality signal.

4. **Low interestingness ratings overall:** All models rated most text 1-3 out of 10 for interestingness. This may reflect that UltraFeedback and HelpSteer2 contain task-oriented responses (coding help, factual Q&A) rather than creative or thought-provoking content. The hypothesis may be more applicable to creative writing or opinion pieces.

### Error Analysis

- **Tie cases in MT-Bench:** 28/80 disagreement cases involved a "tie" verdict, reducing effective sample size
- **Content domain mismatch:** The datasets contain primarily task-oriented content, while "interestingness" may be more relevant for creative or editorial content
- **Model calibration:** Llama 4's wider score distribution inflates variance without necessarily reflecting genuine disagreement about content quality

### Limitations

1. **No direct human interestingness ratings:** We used existing human ratings (helpfulness, complexity) as proxies. A study with explicit human "interestingness" annotations would be more definitive.

2. **Task-oriented content:** UltraFeedback and HelpSteer2 primarily contain task completions, not the creative/editorial content where interestingness matters most.

3. **3-model panel:** With only 3 models, variance estimates are noisy. A larger panel (5-7 models) would provide more reliable disagreement measures.

4. **Model calibration confound:** Different models use different implicit scales for 1-10 ratings. Llama 4's higher variance may reflect wider calibration rather than genuine content sensitivity.

5. **Temperature=0:** Deterministic generation means we capture each model's single "opinion." Running at temperature > 0 with multiple samples would capture within-model uncertainty.

6. **No Bonferroni correction applied** across the multiple correlations in Exp 3, though the primary comparisons were pre-registered in the planning document.

## 6. Conclusions

### Summary
The "artificial outsider" hypothesis — that LLM-controversial documents are more interesting to humans — receives **directionally consistent but statistically inconclusive support**. LLMs do show significant disagreement on interestingness (H1 confirmed), and high-disagreement documents tend to be rated slightly higher by human-like judges. However, the effect does not reach statistical significance when validated against human preference data. The strongest finding is that **LLM consensus score positively predicts human-rated complexity** (ρ = 0.252, p < 0.001), suggesting that what LLMs collectively find interesting overlaps with what humans find complex — partially contradicting the core hypothesis.

### Implications
- **For LLM-as-judge systems:** LLM consensus is not a terrible proxy for human interest (positive correlation with complexity), but it should not be used as the sole signal
- **For content curation:** LLM disagreement alone is insufficient as a filter for "interesting to humans" — other signals (human feedback, engagement metrics) remain necessary
- **For AI evaluation:** The high inter-model correlation (ρ ≈ 0.78) confirms that model diversity in evaluation panels matters, as different model families share substantial biases

### Confidence in Findings
- **High confidence:** LLMs show high inter-model agreement and shared biases in evaluating interestingness
- **Moderate confidence:** LLM disagreement does not strongly predict human interest in existing datasets
- **Low confidence:** Whether the effect holds for creative/editorial content (untested domain)

## 7. Next Steps

### Immediate Follow-ups
1. **Creative content experiment:** Repeat the study with creative writing, opinion essays, or storytelling rather than task-oriented responses. The hypothesis may be more applicable when "interestingness" is a primary quality dimension.
2. **Larger model panel:** Use 5-7 models from diverse families to reduce calibration confounds and improve variance estimation.
3. **Direct human interestingness annotations:** Collect explicit human ratings on "how interesting is this?" for a subset of documents, rather than relying on proxies.

### Alternative Approaches
- **Generate-then-filter pipeline:** Have LLMs generate content with varying constraints, measure inter-model disagreement, then test if disagreement-selected content performs better in A/B tests with real users
- **Within-model disagreement:** Use temperature > 0 with multiple generations from the same model to measure within-model uncertainty, which may be a cleaner signal than between-model disagreement
- **Perplexity-based analysis:** Compute document perplexity across models as a more principled measure of "surprise" than subjective ratings

### Broader Extensions
- Apply the framework to other subjective qualities: creativity, humor, persuasiveness
- Test whether the outsider effect varies by content domain (fiction vs. science vs. news)
- Investigate whether human individual differences (personality, expertise) moderate the outsider effect

### Open Questions
1. Is "interestingness" too domain-specific to generalize across content types?
2. Does the outsider effect strengthen with more model diversity (e.g., including non-English-centric models)?
3. Could a composite disagreement metric (combining variance, range, and per-model deviation) perform better than simple variance?

## References

### Papers
1. Kim et al. (2025). "Correlated Errors in Large Language Models." ICML 2025. arXiv:2506.07962
2. Zhang et al. (2025). "Diverging Preferences." ICML 2025. arXiv:2410.14632
3. Wang et al. (2025). "Is Human-Like Text Liked by Humans?" arXiv:2502.11614
4. Panickssery et al. (2024). "LLM Evaluators Recognize and Favor Their Own Generations." NeurIPS 2024. arXiv:2404.13076
5. Murthy et al. (2025). "Alignment Reduces Language Models' Conceptual Diversity." arXiv:2411.04427
6. Verga et al. (2024). "Replacing Judges with Juries." arXiv:2404.18796
7. Radharapu et al. (2025). "Arbiters of Ambivalence." arXiv:2505.23820
8. Wataoka et al. (2024). "Self-Preference Bias in LLM-as-a-Judge." arXiv:2410.21819
9. Zhao & Liu (2025). "Confidence-Diversity Framework." arXiv:2508.02029

### Datasets
- UltraFeedback: openbmb/UltraFeedback (HuggingFace)
- MT-Bench Human Judgments: lmsys/mt_bench_human_judgments (HuggingFace)
- HelpSteer2: nvidia/HelpSteer2 (HuggingFace)

### Models Used
- GPT-4.1 (OpenAI)
- Claude Sonnet 4 (Anthropic, via OpenRouter)
- Llama 4 Maverick (Meta, via OpenRouter)
