# Resources Catalog

## Summary

Resources gathered for testing the hypothesis: "LLM-written documents that other LLMs do not find as interesting are more likely to be interesting to humans than LLM-written documents that all LLMs like."

## Papers

Total papers downloaded: 18

| # | Title | Authors | Year | File | Relevance |
|---|-------|---------|------|------|-----------|
| 1 | Correlated Errors in LLMs | Kim et al. | 2025 | papers/2506.07962_correlated_errors_llm.pdf | Core |
| 2 | Diverging Preferences | Zhang et al. | 2025 | papers/2410.14632_diverging_preferences.pdf | Core |
| 3 | Is Human-Like Text Liked by Humans? | Wang et al. | 2025 | papers/2502.11614_human_like_text_liked.pdf | Core |
| 4 | LLM Evaluators Favor Own Generations | Panickssery et al. | 2024 | papers/2404.13076_llm_evaluators_favor_own.pdf | Core |
| 5 | Alignment Reduces Diversity | Murthy et al. | 2025 | papers/2411.04427_one_fish_two_fish_diversity.pdf | Core |
| 6 | Replacing Judges with Juries (PoLL) | Verga et al. | 2024 | papers/2404.18796_replacing_judges_juries.pdf | Core |
| 7 | Arbiters of Ambivalence | Radharapu et al. | 2025 | papers/2505.23820_arbiters_ambivalence.pdf | High |
| 8 | MT-Bench and Chatbot Arena | Zheng et al. | 2023 | papers/2306.05685_judging_llm_judge_mtbench.pdf | High |
| 9 | Auto Detection when Humans Fooled | Ippolito et al. | 2019 | papers/1911.00650_auto_detection_generated_text.pdf | Medium |
| 10 | Confidence-Diversity Framework | Zhao & Liu | 2025 | papers/2508.02029_confidence_diversity_framework.pdf | High |
| 11 | Human Heuristics for AI Language | Jakesch et al. | 2022 | papers/2206.07271_human_heuristics_ai_language.pdf | Medium |
| 12 | Self-Preference Bias | Wataoka et al. | 2024 | papers/2410.21819_self_preference_bias_judge.pdf | High |
| 13 | Fine-tuning for Diverse Agreement | — | 2022 | papers/2211.15006_fine_tuning_agreement_diverse.pdf | Medium |
| 14 | LLM-as-a-judge Survey | — | 2024 | papers/2411.16594_generation_to_judgment_survey.pdf | Medium |
| 15 | Beyond Correlation | Elangovan et al. | 2024 | papers/2410.03775_beyond_correlation_human_uncertainty.pdf | High |
| 16 | Humans or LLMs as Judge | — | 2024 | papers/2402.10669_humans_llms_judge_bias.pdf | Medium |
| 17 | NoveltyBench | — | 2025 | papers/2504.05228_noveltybench_humanlike_diversity.pdf | High |
| 18 | Diversity & Quality of LLM Content | — | 2025 | papers/2504.12522_diversity_quality_llm_content.pdf | High |

## Datasets

Total datasets downloaded: 6 (2 additional require authentication)

| Name | Source | Size | Task | Location | Priority |
|------|--------|------|------|----------|----------|
| UltraFeedback | openbmb/UltraFeedback | 63,967 rows | Multi-LLM evaluation | datasets/ultrafeedback/ | Highest |
| HelpSteer2 | nvidia/HelpSteer2 | 21,362 rows | Human multi-aspect ratings | datasets/helpsteer2/ | High |
| MT-Bench | lmsys/mt_bench_human_judgments | 5,755 rows | Human vs GPT-4 judgments | datasets/mt_bench/ | High |
| Anthropic HH-RLHF | Anthropic/hh-rlhf | 169,352 rows | Human preference pairs | datasets/hh_rlhf/ | Medium |
| Prism Alignment | HannahRoseKirk/prism-alignment | 76,382 rows | Diverse annotator prefs | datasets/prism/ | High |
| WildBench v2 | allenai/WildBench | 1,024 rows | Real-world evaluation | datasets/wildbench/ | Medium |

See datasets/README.md for download instructions and detailed documentation.

## Code Repositories

Total repositories cloned: 3

| Name | URL | Purpose | Location |
|------|-----|---------|----------|
| Correlated Errors | github.com/nikhgarg/llm_correlated_errors_public | Inter-model correlation analysis | code/correlated_errors/ |
| Arena Hard | github.com/lm-sys/arena-hard | Multi-model evaluation framework | code/arena_hard/ |
| One Fish Two Fish | github.com/skmur/onefish-twofish | Diversity measurement methods | code/onefish_twofish/ |

See code/README.md for detailed descriptions.

## Search Strategy

1. **Paper-finder (diligent mode)** with three complementary queries:
   - "LLM as judge human preference disagreement" (285 papers)
   - "LLM generated text detection human evaluation" (202 papers)
   - "cross-model agreement LLM evaluation diversity" (66 papers)
2. **Selection criteria:** Prioritized papers scoring 3/3 relevance from paper-finder. Deep-read the 6 most directly relevant papers; skimmed remaining 12.
3. **Datasets:** Searched HuggingFace for datasets with multi-LLM evaluations and human preference annotations.

## Recommendations for Experiment Design

### Primary Dataset: UltraFeedback
- 63,967 instructions, each with 4 LLM responses rated on multiple dimensions
- Compute inter-LLM agreement per response (Shannon entropy of ratings)
- Identify "outsider" responses: high disagreement among LLM evaluators

### Experimental Pipeline
1. **From existing data (UltraFeedback):** Compute LLM agreement scores → identify high/low agreement subsets → collect human interestingness ratings → test correlation
2. **New generation experiment:** Generate documents with multiple LLMs → have multiple LLMs rate interestingness → compute agreement → collect human ratings → test hypothesis
3. **Validation:** Cross-reference with MT-Bench (human vs GPT-4), HelpSteer2 (human multi-aspect), and Prism (annotator diversity)

### Baseline Methods
- Single strong LLM judge (GPT-4) as baseline
- Random selection as lower bound
- Majority-vote panel as comparison

### Key Metrics
- Inter-LLM agreement: Shannon entropy, variance of scores across models
- Human interestingness: Likert scale ratings from diverse annotators
- Correlation: Spearman/Pearson between LLM disagreement and human ratings
- Per-annotator analysis: Does the effect hold for individual humans or only in aggregate?
