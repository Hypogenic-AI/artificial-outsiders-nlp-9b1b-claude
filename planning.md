# Research Plan: Artificial Outsiders

## Motivation & Novelty Assessment

### Why This Research Matters
LLM-as-a-judge is becoming the default evaluation paradigm for AI-generated content, yet recent work shows LLMs have correlated errors (Kim et al., 2025), self-preference biases (Panickssery et al., 2024), and alignment-induced homogeneity (Murthy et al., 2025). If LLM consensus systematically misses what humans find interesting, then current content curation and evaluation pipelines may be filtering out the most engaging content. Understanding when LLM disagreement is a *positive* signal for human interest has direct implications for content recommendation, creative writing tools, and AI evaluation design.

### Gap in Existing Work
The literature review reveals extensive work on LLM-as-judge biases and inter-model correlation, but **no study directly tests whether LLM disagreement on "interestingness" predicts human interest**. Most work focuses on helpfulness/correctness; "interestingness" as a target variable is entirely unstudied. The "artificial outsider" concept—that documents rejected by LLM consensus may appeal to humans—is novel.

### Our Novel Contribution
We directly test whether inter-LLM disagreement on document interestingness serves as a positive signal for human preference. We combine real multi-LLM API evaluations with existing human judgment data to provide the first empirical evidence for or against the "artificial outsider" hypothesis.

### Experiment Justification
- **Experiment 1 (Multi-LLM Interestingness Rating):** Establishes whether LLMs agree or disagree on interestingness, and characterizes the "outsider" documents.
- **Experiment 2 (Human-LLM Disagreement Analysis on MT-Bench):** Validates whether documents humans prefer but LLMs reject share outsider characteristics.
- **Experiment 3 (HelpSteer2 Cross-Validation):** Uses human multi-dimensional ratings to test if LLM-rated "outsider" qualities correlate with human-rated complexity/engagement.

## Research Question
Do LLM-written documents that receive **divergent** interestingness ratings from multiple LLMs correlate with **higher** human interest ratings, compared to documents where all LLMs agree the content is interesting?

## Hypothesis Decomposition
- **H1:** Multiple LLMs show significant disagreement when rating "interestingness" of LLM-generated text (variance > expected by noise alone).
- **H2:** Documents with high inter-LLM disagreement on interestingness receive higher human preference ratings than consensus-liked documents.
- **H3:** The linguistic features of "outsider" documents (high LLM disagreement) differ systematically from consensus documents (e.g., vocabulary richness, structural novelty).
- **H4:** In MT-Bench data, responses preferred by humans but not by GPT-4 exhibit outsider-like characteristics.

## Proposed Methodology

### Approach
Three complementary experiments using real LLM APIs and existing human-annotated datasets:

1. **Multi-LLM Panel Rating** of sampled UltraFeedback responses on "interestingness" using 3 diverse LLMs
2. **MT-Bench disagreement analysis** comparing human vs GPT-4 judgments
3. **HelpSteer2 validation** correlating multi-LLM interestingness agreement with human complexity/helpfulness ratings

### Experimental Steps

#### Experiment 1: Multi-LLM Interestingness Rating
1. Sample 200 responses from UltraFeedback (stratified by source model and GPT-4 score)
2. Prompt GPT-4.1, Claude Sonnet, and Gemini 2.5 Pro (via OpenRouter) to rate each on interestingness (1-10)
3. Compute inter-LLM agreement: variance, Shannon entropy, Kendall's W
4. Split into quartiles: high-agreement vs low-agreement documents
5. Analyze linguistic features differentiating quartiles

#### Experiment 2: MT-Bench Human-LLM Disagreement
1. Load MT-Bench human and GPT-4 judgments (3,355 human + 2,400 GPT-4)
2. Identify cases where human and GPT-4 disagree on winner
3. For disagreement cases, send both responses to multi-LLM panel for interestingness rating
4. Test if human-preferred responses are "outsiders" (high inter-LLM variance)

#### Experiment 3: HelpSteer2 Validation
1. Sample 200 responses from HelpSteer2 (with human complexity + helpfulness ratings)
2. Have multi-LLM panel rate interestingness
3. Test correlation: LLM disagreement vs human complexity rating
4. Test if high-complexity human-rated documents are "outsiders" by LLM standards

### Baselines
- **Random baseline:** Expected agreement under random rating
- **Single-LLM judge:** GPT-4.1 alone as interestingness predictor
- **Consensus baseline:** Average LLM rating as predictor of human interest

### Evaluation Metrics
- **Inter-LLM agreement:** Variance of ratings, Shannon entropy, Kendall's W
- **Human preference correlation:** Spearman ρ between LLM disagreement and human ratings
- **Effect size:** Cohen's d between outsider and consensus groups
- **Linguistic features:** Type-token ratio, sentence length variance, vocabulary richness

### Statistical Analysis Plan
- Spearman rank correlation for agreement-interest relationship (α = 0.05)
- Mann-Whitney U test for outsider vs consensus group comparison
- Bootstrap confidence intervals (1000 resamples)
- Bonferroni correction for multiple comparisons across experiments

## Expected Outcomes
- **If hypothesis supported:** Negative correlation between LLM agreement and human interest (i.e., more LLM disagreement → higher human interest)
- **If hypothesis refuted:** Positive or null correlation (LLM consensus predicts human interest)
- **Partial support:** Effect may hold for specific content types or LLM combinations

## Timeline and Milestones
1. Environment setup + data prep: 15 min
2. Experiment 1 (Multi-LLM rating): 45 min (API calls + analysis)
3. Experiment 2 (MT-Bench analysis): 30 min
4. Experiment 3 (HelpSteer2 validation): 30 min
5. Statistical analysis + visualization: 30 min
6. Documentation (REPORT.md): 30 min

## Potential Challenges
- API rate limits → use exponential backoff, batch requests
- Cost management → sample strategically, ~600 API calls total (~$20-30)
- LLM rating consistency → use temperature=0, repeat subset for reliability check
- "Interestingness" is subjective → use clear rubric in prompt, analyze per-model biases

## Success Criteria
1. Complete all 3 experiments with statistically valid sample sizes (n≥100)
2. Report correlation between LLM disagreement and human interest with confidence intervals
3. Identify at least 3 linguistic features that differentiate outsider from consensus documents
4. Deliver REPORT.md with actual results, plots, and statistical tests
