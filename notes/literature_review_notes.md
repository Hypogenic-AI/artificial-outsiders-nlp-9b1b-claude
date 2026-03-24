# Detailed Literature Review Notes for "Artificial Outsiders" Project

**Hypothesis:** "LLM-written documents that other LLMs do not find as interesting are more likely to be interesting to humans than LLM-written documents that all LLMs like."

---

## Paper 1: Correlated Errors in Large Language Models
- **Citation:** Kim, Garg, Peng & Garg (2025). ICML 2025.
- **File:** `papers/2506.07962_correlated_errors_llm.pdf`

### Methodology
- Large-scale empirical evaluation of pairwise error correlation across LLMs using three datasets: HuggingFace Open LLM Leaderboard (349 LLMs on 12,032 MCQs), HELM leaderboard (71 LLMs on 14,042 MCQs), and a resume-screening task (20 LLMs on 1,800 resume-job pairs).
- Primary metric: **agreement rate when both models are wrong** -- when two models both err, how often do they choose the same wrong answer?
- Regression analysis on pairwise error agreement rates, conditioning on model features (same company, same architecture, accuracy, model size).
- Two downstream case studies: (1) LLM-as-judge evaluation bias and (2) hiring market simulations for algorithmic monoculture effects.

### Datasets Used
- HuggingFace Open LLM Leaderboard v2 (MMLU questions, 349 models)
- Stanford HELM leaderboard (MMLU questions, 71 models)
- Custom resume-job description evaluation dataset (30 job descriptions, 60 resumes, 20 LLMs from Meta, Mistral, Amazon, Anthropic, OpenAI)

### Baselines
- Random agreement rate (1/3 for HELM with 4-choice MCQ; 0.127 for HuggingFace with variable choices)
- Uniformly random firm preferences (for hiring simulation)

### Key Results
- **Models substantially agree even when both wrong:** Mean agreement rate 0.423 (HuggingFace) and 0.6 (HELM), roughly double the random baselines.
- **More accurate models have MORE correlated errors:** Even after controlling for same provider, same architecture, similar size -- individually accurate model pairs have higher error correlation. This is the critical finding.
- **Same provider and architecture increase correlation:** Regression shows significant effects for same company (+0.066 HF, +0.022 HELM) and same architecture (+0.076 HF).
- **LLM-as-judge is biased by correlation:** Judge models systematically inflate accuracy of less-accurate models (especially from the same provider/family) due to correlated errors.
- **Hiring monoculture effects confirmed:** With 20 firms using random LLMs, ~20% of applicants are still systemically excluded (vs. near-0% with truly random preferences). Systemic exclusion rate remains high even with diverse LLMs because of underlying correlation.
- R-squared of regression models: 0.34 (HuggingFace), 0.613 (HELM), 0.415 (Resumes).

### Code/Data Links
- https://github.com/nikhgarg/llm_correlated_errors_public/

### Relevance to Hypothesis
- **HIGHLY RELEVANT.** This paper provides the foundational empirical evidence that LLMs converge on the same errors and preferences, especially as they become more accurate. This directly supports the premise that "documents all LLMs like" reflect correlated biases rather than genuine quality. If LLMs have highly correlated errors and preferences, then LLM-consensus "interestingness" ratings would reflect shared model biases rather than objective quality. Documents that break from this consensus (i.e., that some LLMs do NOT find interesting) may be tapping into dimensions of quality that LLMs systematically miss -- dimensions that humans might value. The finding that newer, more capable models are MORE correlated strengthens the argument for using LLM disagreement as a signal.

---

## Paper 2: Diverging Preferences: When do Annotators Disagree and do Models Know?
- **Citation:** Zhang, Wang, Hwang, Dong, Delalleau, Choi, Choi, Ren & Pyatkin (2025). ICML 2025.
- **File:** `papers/2410.14632_diverging_preferences.pdf`

### Methodology
- Analysis of diverging preferences in two human-labeled preference datasets (MultiPref and HelpSteer2).
- Development of a 10-category taxonomy of disagreement sources spanning 4 high-level classes: Task (underspecification), Response Style (verbosity, format, aesthetic taste, complexity, safety, capabilities), Refusals (comply vs. refuse, refuse vs. refuse), and Errors (hallucinations, degenerate outputs).
- Training and evaluation of standard reward models (Bradley-Terry, MSE-Regression) and novel distributional reward models (Mean-Var KL, Classification KL).
- Analysis of LLM-as-Judge behavior on diverging vs. high-agreement preference examples.

### Datasets Used
- **MultiPref:** 10K preference pairs, each annotated by 4 annotators (inter-rater kappa = 0.268). 39% show diverging preferences.
- **HelpSteer2:** 12K preference pairs, annotated by 3-5 annotators (inter-rater kappa = 0.389). 24% show diverging preferences.
- **WildBench:** LLM-as-Judge benchmark from real user interactions.
- **CocoNot:** Underspecified prompts dataset.

### Baselines
- Standard Bradley-Terry reward models (aggregated and all-annotations)
- MSE-Regression reward models
- Skywork-Reward-Gemma-2-27B-v0.2
- Llama-3.1-Nemotron-70B-Reward

### Key Results
- **30%+ of preference examples show genuine diverging preferences** -- these are NOT noise but reflect real differences in annotator perspectives.
- **75%+ of disagreements stem from individual predilections** (response style, verbosity, complexity, task underspecification) rather than annotator errors.
- **Standard reward models fail to distinguish diverging from high-agreement preferences:** They predict similar reward gaps for both (e.g., P(Chosen > Rejected) = 0.80 for diverging prefs vs. 0.79 for high-agreement on MultiPref).
- **Distributional reward models can identify diverging preferences:** Mean-Var (KL) achieves 0.615 Diverging ID AUROC on MultiPref vs. ~0.45 for standard models.
- **LLM-as-Judge exhibits systematic biases on diverging preferences:** Identifies a "winner" 73.8% of the time on diverging preferences (vs. 73.1% on high-agreement) in MultiPref. Favors compliance over refusal (68% win rate for compliant responses). Prefers "overton" responses (avg score 8.48) over clarifying questions (avg 6.94).

### Code/Data Links
- MultiPref-Disagreements and HelpSteer2-Disagreements datasets released (individual annotations of existing datasets).

### Relevance to Hypothesis
- **HIGHLY RELEVANT.** This paper demonstrates that both human annotators AND LLM judges have systematic biases in what they prefer -- especially favoring verbose, formatted, compliant responses. The finding that LLM-as-Judge methods consistently pick winners even when humans genuinely disagree supports the idea that LLM preferences reflect a narrow "consensus preference" that may not align with diverse human tastes. If LLMs systematically prefer certain response styles (verbose, formatted, compliant) and cannot detect when preferences genuinely diverge, then documents that "all LLMs like" may simply be those exhibiting these LLM-favored surface features. Documents that break from this pattern (that LLMs disagree about) may offer the diversity, authenticity, and nuance that specific humans actually value.

---

## Paper 3: Is Human-Like Text Liked by Humans? Multilingual Human Detection and Preference Against AI
- **Citation:** Wang, Xing, Mansurov, Puccetti, Xie et al. (2025). arXiv:2502.11614.
- **File:** `papers/2502.11614_human_like_text_liked.pdf`

### Methodology
- Comprehensive case study on 16 datasets, 9 languages, 9 domains, 11 SOTA LLMs.
- 19 expert native-speaker annotators performed human detection (identifying human vs. machine text) across ~9K instances in four evaluation settings (pair-binary, pair-four-class, single-binary, triplet-three-class).
- Fill-the-gap survey: annotators evaluated whether improved prompts bridged gaps between human and machine text.
- Human preference study: annotators chose between human-written text, original machine text, improved machine text, or "none."

### Datasets Used
- 16 datasets across: Arabic (dialect tweets, EASC summaries, Youm7 news, SANAD news), Chinese (Zhihu QA, student essays, government reports), English (PeerSum reviews), Hindi (BBC news), Italian (DICE news), Japanese (BBC news via XLSUM), Kazakh (Wikipedia via KazQAD), Russian (Lenta.ru news, academic summaries), Vietnamese (Wikipedia, news).
- LLMs used for generation: GPT-4o, Claude-3.5-Sonnet, Qwen-turbo, ChatGLM4, Baichuan2, AceGPT, Anita, Llama3-405B, Vikhr-Nemo-12B.

### Key Results
- **Expert annotators achieve 87.6% average detection accuracy** -- challenging previous claims of random-guess performance.
- **Five distinguishable signals between human and machine text:** (1) Human text is more informative and concrete (specific names, dates, URLs); (2) Machine text lacks regional/cultural/religious nuances; (3) Human text varies substantially in length, structure, style, sentiment; (4) Machine text has formulaic formatting (bullet points, markdown); (5) Machine text shows language mixing.
- **Prompting can partially bridge gaps:** Improved prompts reduced detection accuracy from 87.6% to 72.5%. About 50% of cases showed full or partial improvement.
- **Humans do NOT always prefer human text:** Preferences split roughly evenly. Key finding: **annotators prefer human text when they can clearly identify its source; when uncertain, they tend to favor machine text.**
- For emotion-rich questions, 3/4 annotators preferred machine-generated responses over human answers (due to mean-spirited Zhihu users).
- Human essays preferred for coherence, sincerity, narrative depth. Machine text seen as "verbose yet superficial, giving an impression of grandiosity without meaning."

### Code/Data Links
- Released: 17K original MGTs, 32K improved MGTs, 13.5K human detection labels, 5K preferences, 1.6K fill-in-gap survey responses, metadata for 19 annotators.

### Relevance to Hypothesis
- **DIRECTLY RELEVANT.** This paper provides crucial evidence that (a) human and LLM text have systematically different qualities, (b) humans do not always prefer human-like text, and (c) preference depends on whether the source is identifiable. The finding that LLM text is "verbose yet superficial" and formulaic -- yet sometimes preferred -- suggests that LLM-consensus "interesting" documents would exhibit these formulaic qualities. Documents that diverge from LLM consensus may exhibit the concreteness, cultural nuance, and structural diversity that experts identify as distinctively human -- and that humans value when they can recognize it.

---

## Paper 4: LLM Evaluators Recognize and Favor Their Own Generations
- **Citation:** Panickssery, Bowman & Feng (2024). NeurIPS 2024.
- **File:** `papers/2404.13076_llm_evaluators_favor_own.pdf`

### Methodology
- Measurement of self-preference (LLMs rating own outputs higher) and self-recognition (LLMs distinguishing own outputs from others') using both pairwise and individual measurement settings.
- Fine-tuning experiments to alter self-recognition capability and measure downstream effects on self-preference.
- Control experiments: fine-tuning on unrelated tasks (length prediction, vowel count, readability) to rule out confounders.
- Label reversal experiments: adding correct/incorrect source labels to test causal relationship.

### Datasets Used
- XSUM (1,000 news articles with human summaries)
- CNN/DailyMail (1,000 news articles with human summaries)
- Models tested: GPT-4, GPT-3.5 Turbo, Llama-2-7b-chat

### Baselines
- Out-of-the-box LLM self-recognition and self-preference scores
- Fine-tuning on control tasks (length, vowel count, Flesch-Kincaid readability)

### Key Results
- **LLMs exhibit self-preference:** On both summarization datasets, all three LLMs disproportionately favor summaries written by themselves over those by other LLMs and humans.
- **Non-trivial self-recognition out of the box:** GPT-4 is 73.5% accurate at distinguishing its own summaries from two other LLMs and humans.
- **Fine-tuning yields near-perfect self-recognition:** >90% accuracy after fine-tuning on 500 examples.
- **Linear correlation between self-recognition and self-preference** (Figure 1): As self-recognition increases, self-preference increases proportionally. This correlation holds across in-domain and out-of-domain evaluations.
- **All models show greatest self-preference against human summaries:** LLMs prefer their own text most strongly when compared to human-written text.
- **Causal direction validated:** Self-recognition causes self-preference (not the reverse). LLM evaluators do not systematically favor fine-tuned model generations over original ones.

### Code/Data Links
- https://bit.ly/llm_self_recognition

### Relevance to Hypothesis
- **HIGHLY RELEVANT.** This paper establishes the mechanism behind why "all LLMs liking" a document is a biased signal: LLMs recognize and prefer text that resembles their own outputs. Documents that all LLMs find interesting likely share the stylistic and structural features common to LLM-generated text. Documents that some LLMs do NOT find interesting may lack these self-similar features, making them more likely to exhibit the human-valued qualities (concreteness, cultural nuance, diversity) that LLMs systematically undervalue. The self-preference bias means LLM consensus on "interestingness" is contaminated by self-recognition, not pure quality assessment.

---

## Paper 5: One Fish, Two Fish, but Not the Whole Sea: Alignment Reduces Language Models' Conceptual Diversity
- **Citation:** Murthy, Ullman & Hu (2025). arXiv:2411.04427.
- **File:** `papers/2411.04427_one_fish_two_fish_diversity.pdf`

### Methodology
- Evaluation of 10 open-source LLMs (7B parameter, 5 aligned/non-aligned pairs) on two domains with rich human behavioral data.
- Domain 1: Word-color associations (199 words, measuring internal vs. population variability in CIELAB color space).
- Domain 2: Conceptual similarity judgments (animals and politicians categories, using Chinese Restaurant Process clustering to estimate latent concepts).
- Two diversity-inducing methods: temperature manipulation (default, 1.5, 2.0) and prompt manipulation (none, persona, random, nonsense).
- Comparison of non-aligned (instruction fine-tuned) vs. aligned (RLHF/RLAIF) model variants within same base family.

### Datasets Used
- Word-color association data from Murthy et al. (2022): 199 words, human participants providing two color associations each.
- Conceptual similarity judgment data from Marti et al. (2023): 10 animals and 10 US politicians.
- Human baselines: heterogeneity metric = 15.82 for color associations; P(multiple concepts) = 0.69 for politicians, 0.43 for animals.

### Models Tested
- Mistral family: Openchat vs. Starling (RLAIF-APA), Mistral-Instruct vs. Zephyr-Mistral (RLAIF-DPO)
- Gemma family: Gemma-Instruct vs. Zephyr-Gemma (RLAIF-DPO)
- Llama family: Llama vs. Llama-Chat (RLHF-PPO), Tulu vs. Tulu-DPO (RLAIF-DPO)

### Key Results
- **No model approaches human-like conceptual diversity** in either domain.
- **Aligned models display LESS diversity than non-aligned counterparts:** Significant negative main effect of alignment (b = -0.495, p < 0.001) in color domain; (b = -0.079, p < 0.001) in concept domain.
- **Prompting is more effective than temperature for increasing diversity:** In color domain, prompting coefficient (b = 0.294) >> temperature coefficient (b = 0.093).
- **Even high temperature does not produce meaningful diversity:** Adding noise increases incoherence, not structured variability.
- **Models fail to capture the politician > animal diversity pattern** seen in humans, possibly because political concepts are more heavily targeted by alignment.
- For abstract words like "optimism" or "fame," models collapse to a handful of interpretable but narrow associations (e.g., "jealousy" = green), while humans show heterogeneous distributions.

### Code/Data Links
- https://github.com/skmur/onefish-twofish

### Relevance to Hypothesis
- **DIRECTLY RELEVANT.** This paper provides the theoretical and empirical basis for why LLM consensus is a homogeneous signal. Aligned LLMs produce less conceptual diversity than even their instruction-tuned counterparts. If we use aligned LLMs to judge "interestingness," they will converge on a narrow band of what they consider interesting -- the "population-average" response. Documents that break from this consensus (that some LLMs find uninteresting) are precisely those that might exhibit the structured, meaningful diversity that humans possess but LLMs lack. The alignment-diversity tradeoff means LLM agreement signals homogeneity, not quality.

---

## Paper 6: Replacing Judges with Juries: Evaluating LLM Generations with a Panel of Diverse Models
- **Citation:** Verga, Hofstatter, Althammer, Su, Piktus, Arkhangorodsky, Xu, White & Lewis (2024). arXiv:2404.18796.
- **File:** `papers/2404.18796_replacing_judges_juries.pdf`

### Methodology
- Proposal of PoLL (Panel of LLm evaluators): using a panel of diverse smaller models instead of a single large judge (GPT-4).
- PoLL composed of 3 models from disjoint families: Command R (Cohere, 35B), Haiku (Anthropic), GPT-3.5 (OpenAI).
- Voting functions: max voting for binary QA tasks, average pooling for Chatbot Arena scoring.
- Three evaluation settings: single-hop QA, multi-hop QA, and Chatbot Arena Hard.
- Human annotation collection for ground truth comparison.

### Datasets Used
- KILT benchmark: Natural Questions, TriviaQA, HotpotQA
- Bamboogle (125 adversarial multi-hop questions)
- Chatbot Arena Hard (500 hard prompts)

### Baselines
- GPT-4 as single judge
- Individual smaller judges (Command R, Haiku, GPT-3.5)
- Exact Match (EM) metric

### Key Results
- **PoLL correlates better with human judgements than GPT-4:** Cohen's kappa on NQ: PoLL 0.763 vs. GPT-4 0.627. Chatbot Arena: PoLL Pearson 0.917 vs. GPT-4 0.817.
- **No single "best" judge across all settings:** GPT-4 was surprisingly weak on KILT evaluations, possibly due to "over-reasoning."
- **GPT-4 shows high variance with minor prompt changes:** Kappa ranges from 0.518 (zero-shot) to 0.725 ("don't overthink" prompt) on NQ.
- **Intra-model bias confirmed and reduced by PoLL:** The highest positive scoring delta for each model occurs when it judges itself. PoLL has lowest spread in scores (SD = 2.2 vs. GPT-3.5's SD = 6.1).
- **GPT-4 judge inflates its own variant's ranking** on Chatbot Arena Hard (ranks GPT-4 variant at position 2 vs. true position 4).
- **PoLL is 7x cheaper** than running a single GPT-4 judge.

### Code/Data Links
- No specific repository mentioned; uses the Arena Hard codebase from Li et al. (2024a) at https://github.com/lm-sys/arena-hard

### Relevance to Hypothesis
- **HIGHLY RELEVANT.** This paper provides both the problem statement and a partial solution that motivates our hypothesis. The key insight is that a diverse panel of models produces better (more human-aligned) judgments than a single powerful model. This directly supports the idea that LLM disagreement is informative -- when models from different families disagree about quality, this disagreement captures something meaningful. Our hypothesis extends this: if LLM disagreement on evaluation is informative (as PoLL shows), then LLM disagreement on "interestingness" of generated documents may also be informative. Documents where LLMs disagree (some find interesting, some don't) may be more interesting to humans precisely because they escape the shared biases of the LLM consensus. The paper also confirms intra-model bias: each model favors its own outputs, further supporting the argument that LLM consensus reflects shared biases rather than genuine quality.

---

## Cross-Paper Synthesis for Hypothesis Support

The six papers collectively build a strong theoretical and empirical foundation for the hypothesis:

1. **LLMs have correlated preferences and errors** (Paper 1): More accurate models converge even more, meaning LLM consensus increasingly reflects shared biases.

2. **Human preferences genuinely diverge where LLMs see consensus** (Paper 2): 30%+ of preferences involve genuine disagreement that reward models and LLM judges fail to detect.

3. **LLM text is detectably different from human text in systematic ways** (Paper 3): Formulaic, lacking cultural nuance, generic -- yet sometimes preferred when source is unknown. This suggests LLM "interestingness" judgments reward these same formulaic qualities.

4. **LLMs recognize and favor text similar to their own** (Paper 4): Self-preference bias means LLM consensus on quality is contaminated by self-recognition, not pure quality assessment.

5. **Alignment reduces conceptual diversity** (Paper 5): The very process that makes LLMs more "helpful" also makes them more homogeneous, meaning their shared preferences become narrower.

6. **Diverse model panels outperform single judges** (Paper 6): Model disagreement is informative, not noise. Documents that escape LLM consensus may capture dimensions of quality that humans value.

**The logical chain:** Aligned LLMs are homogeneous (Paper 5) and have correlated errors/preferences (Paper 1). They recognize and prefer their own style (Paper 4), fail to detect genuine preference disagreements (Paper 2), and produce text that is systematically different from human text in ways humans can detect (Paper 3). A diverse panel that leverages disagreement better approximates human judgment (Paper 6). Therefore, LLM-generated documents that break from LLM consensus -- that some LLMs do NOT find interesting -- are more likely to exhibit the diversity, concreteness, and cultural nuance that humans value.
