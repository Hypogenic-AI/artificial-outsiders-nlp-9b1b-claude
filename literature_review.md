# Literature Review: Artificial Outsiders

**Hypothesis:** LLM-written documents that other LLMs do not find as interesting are more likely to be interesting to humans than LLM-written documents that all LLMs like.

## Research Area Overview

This research sits at the intersection of LLM evaluation (LLM-as-a-judge), human preference modeling, and output diversity. The core question is whether inter-LLM disagreement about text quality/interestingness serves as a useful signal for predicting human preference. Recent work has established that LLMs exhibit correlated biases, self-preference, and reduced diversity after alignment -- creating conditions where LLM consensus may be an anti-signal for human interest.

## Key Papers

### 1. Correlated Errors in Large Language Models (Kim et al., 2025)
- **Source:** ICML 2025 | arXiv:2506.07962
- **Key Contribution:** Large-scale empirical demonstration that 350+ LLMs have highly correlated errors (60% agreement when both wrong on HELM). More accurate models are MORE correlated.
- **Datasets:** HuggingFace Open LLM Leaderboard (349 models), HELM (71 models), custom resume-screening (20 models)
- **Results:** Error agreement rate ~2x random baseline. Same-provider models even more correlated. LLM-as-judge systematically inflates accuracy for correlated models.
- **Code:** github.com/nikhgarg/llm_correlated_errors_public
- **Relevance:** Foundational evidence that LLM consensus reflects shared biases, not objective quality. Documents "all LLMs like" may simply match these shared biases.

### 2. Diverging Preferences (Zhang et al., 2025)
- **Source:** ICML 2025 | arXiv:2410.14632
- **Key Contribution:** 30%+ of human preference annotations show genuine disagreement (not noise), but standard reward models and LLM judges fail to detect this, making decisive choices where humans genuinely disagree.
- **Datasets:** MultiPref (10K pairs, 4 annotators each), HelpSteer2 (12K pairs, 3-5 annotators)
- **Results:** 75%+ of disagreements stem from individual predilections (style, complexity, verbosity). LLM-as-Judge picks a "winner" 73.8% of the time even on genuinely ambiguous pairs.
- **Relevance:** LLM judges impose false consensus where human preferences genuinely diverge.

### 3. Is Human-Like Text Liked by Humans? (Wang et al., 2025)
- **Source:** arXiv:2502.11614
- **Key Contribution:** Expert annotators detect LLM text at 87.6% accuracy across 9 languages. LLM text characterized as "verbose yet superficial." Humans prefer human text when source is identifiable.
- **Datasets:** 16 datasets across 9 languages, 9 domains, 11 LLMs
- **Results:** Five distinguishable human vs. machine signals: informativeness, cultural nuance, structural diversity, formatting patterns, language mixing. Humans don't always prefer human text but do when they can identify it.
- **Relevance:** Identifies the specific qualities that make LLM-consensus text formulaic and what humans value instead.

### 4. LLM Evaluators Recognize and Favor Their Own Generations (Panickssery et al., 2024)
- **Source:** NeurIPS 2024 | arXiv:2404.13076
- **Key Contribution:** LLMs exhibit self-preference bias with a causal link to self-recognition. GPT-4 achieves 73.5% self-recognition accuracy; linear correlation between recognition and preference.
- **Datasets:** XSUM, CNN/DailyMail (1K articles each)
- **Results:** All models favor own outputs most strongly when compared to human-written text. Self-preference increases with self-recognition ability.
- **Code:** bit.ly/llm_self_recognition
- **Relevance:** LLM consensus on "interestingness" is contaminated by self-recognition -- they prefer text resembling their own outputs.

### 5. Alignment Reduces Language Models' Conceptual Diversity (Murthy et al., 2025)
- **Source:** arXiv:2411.04427
- **Key Contribution:** Aligned models show significantly less conceptual diversity than non-aligned counterparts (b = -0.495, p < 0.001). No model reaches human-level diversity.
- **Datasets:** Word-color associations (199 words), conceptual similarity judgments (animals, politicians)
- **Results:** Alignment (RLHF/DPO) reduces diversity. Prompting more effective than temperature for increasing diversity. Models fail to capture human-like diversity patterns.
- **Code:** github.com/skmur/onefish-twofish
- **Relevance:** Alignment makes LLMs homogeneous -- their shared preferences become narrower, making consensus a signal of homogeneity not quality.

### 6. Replacing Judges with Juries (Verga et al., 2024)
- **Source:** arXiv:2404.18796
- **Key Contribution:** A diverse panel of smaller models (PoLL) outperforms GPT-4 as single judge. Pearson correlation with human judgments: PoLL 0.917 vs. GPT-4 0.817 on Chatbot Arena.
- **Datasets:** KILT (NQ, TriviaQA, HotpotQA), Bamboogle, Chatbot Arena Hard
- **Results:** No single best judge across settings. Intra-model bias confirmed (each model inflates own ranking). PoLL reduces bias and is 7x cheaper.
- **Relevance:** Model disagreement is informative, not noise. Diversity in evaluation improves alignment with human judgment.

### 7. Arbiters of Ambivalence (Radharapu et al., 2025)
- **Source:** arXiv:2505.23820
- **Key Contribution:** LLMs collapse disagreement when acting as judges on no-consensus tasks, taking decisive stances where humans genuinely disagree.
- **Relevance:** HIGH -- directly shows LLM judges cannot represent genuine human disagreement.

### 8. Self-Preference Bias in LLM-as-a-Judge (Wataoka et al., 2024)
- **Source:** arXiv:2410.21819
- **Key Contribution:** LLMs favor low-perplexity (familiar) text while humans do not show this bias.
- **Relevance:** HIGH -- the perplexity mechanism explains why LLMs converge: they prefer statistically expected text.

### 9. Beyond Correlation (Elangovan et al., 2024)
- **Source:** arXiv:2410.03775
- **Key Contribution:** LLM-as-judge matches humans mainly on uncertain samples but falls below human agreement on clear-consensus items.
- **Relevance:** HIGH -- LLM-human correlation is inflated by ambiguous cases.

### 10. NoveltyBench (2025)
- **Source:** arXiv:2504.05228
- **Key Contribution:** LLMs generate significantly less diverse outputs than humans; larger models often show LESS diversity (mode collapse).
- **Relevance:** HIGH -- demonstrates generative mode collapse, the production-side counterpart to evaluation convergence.

### 11. Diversity and Quality of LLM Content (2025)
- **Source:** arXiv:2504.12522
- **Key Contribution:** Introduces "effective semantic diversity" -- diversity among quality-passing outputs. Preference-tuned models produce greater effective diversity than base models.
- **Relevance:** HIGH -- methodologically important for operationalizing "interesting" as quality-gated diversity.

### 12. Confidence-Diversity Framework (Zhao & Liu, 2025)
- **Source:** arXiv:2508.02029
- **Key Contribution:** Inter-model diversity (Shannon entropy) predicts LLM reliability (R²=0.979). High diversity = items needing human review.
- **Relevance:** HIGH -- directly operationalizes inter-model disagreement as a calibration signal.

## Common Methodologies

- **LLM-as-Judge evaluation:** Using LLMs to score or rank other LLM outputs (Papers 1, 2, 4, 6, 7, 8, 9)
- **Pairwise preference comparison:** Bradley-Terry models, Elo ratings (Papers 2, 6)
- **Multi-model panel evaluation:** Using diverse model panels instead of single judges (Papers 6, 12)
- **Diversity measurement:** Shannon entropy, conceptual diversity metrics, perplexity-based measures (Papers 5, 10, 11, 12)
- **Human annotation with individual annotator tracking:** Capturing per-annotator preferences (Papers 2, 3)

## Standard Baselines

- GPT-4 as single judge (most common baseline for LLM-as-judge)
- Bradley-Terry reward models (standard for preference learning)
- Exact Match / ROUGE (for factual QA tasks)
- Random agreement rate (for correlation analysis)

## Evaluation Metrics

- **Cohen's kappa / Krippendorff's alpha:** Inter-rater agreement
- **Pearson/Spearman correlation:** Human-LLM judgment correlation
- **Win rate / Elo rating:** Pairwise preference aggregation
- **Shannon entropy:** Inter-model diversity
- **Perplexity:** Text familiarity to models
- **AUROC:** For detecting diverging preferences

## Gaps and Opportunities

1. **No study directly tests the "artificial outsider" hypothesis:** No work has systematically checked whether LLM-disagreement documents are rated more interesting by humans.
2. **Missing: interestingness as a target variable:** Most work focuses on helpfulness, correctness, or preference -- not "interestingness" specifically.
3. **Missing: generative outsiders:** Studies focus on evaluation disagreement but not on deliberately generating content that escapes LLM consensus.
4. **Opportunity: UltraFeedback as test bed:** The multi-LLM evaluation structure enables computing inter-LLM agreement and identifying outsider responses.

## Recommendations for Experiment

### Primary Datasets
1. **UltraFeedback** -- compute inter-LLM agreement scores, identify outsider responses
2. **MT-Bench Human Judgments** -- validate against human preferences where LLM and human judgments diverge
3. **HelpSteer2** -- multi-dimensional human ratings for fine-grained analysis
4. **Prism** -- individual annotator preferences for studying human diversity

### Recommended Approach
1. Generate diverse documents using multiple LLMs with varied prompts/temperatures
2. Have multiple LLMs rate each document on "interestingness"
3. Compute inter-LLM agreement (e.g., Shannon entropy of ratings)
4. Collect human interestingness ratings
5. Test correlation: do documents with LOW inter-LLM agreement have HIGHER human interestingness?

### Key Metrics
- Inter-LLM agreement (Shannon entropy, variance of scores across models)
- Human interestingness ratings (Likert scale)
- Correlation between LLM disagreement and human ratings
- Perplexity of documents across models (as mechanistic explanation)

### Methodological Considerations
- Control for text quality (use "effective diversity" -- only count diverse items above quality threshold)
- Use diverse LLM panel for evaluation (different model families, sizes)
- Track individual human annotators (not just aggregated preferences)
- Consider both self-generated and cross-generated text scenarios
