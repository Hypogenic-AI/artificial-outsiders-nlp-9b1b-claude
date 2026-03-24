# Datasets for "Artificial Outsiders" Research

Research hypothesis: "LLM-written documents that other LLMs do not find as interesting are more likely to be interesting to humans than LLM-written documents that all LLMs like."

## Downloaded Datasets

### 1. UltraFeedback (HIGHEST PRIORITY)
- **Source:** `openbmb/UltraFeedback`
- **Size:** 63,967 rows (train), ~353 MB on disk
- **Columns:** `source`, `instruction`, `models`, `completions`, `correct_answers`, `incorrect_answers`
- **Why it matters:** Each row contains an instruction answered by 4 different LLMs (e.g., alpaca-7b, starchat, vicuna-33b, pythia-12b). Each completion includes multi-aspect annotations (helpfulness, honesty, instruction_following, truthfulness) with numeric ratings and rationales. This is the closest match to our hypothesis -- we can identify responses where LLM evaluators disagree and cross-reference with quality signals.
- **Key structure:** `completions` is a list of dicts, each with `model`, `response`, `annotations` (dict of aspect -> Rating/Rationale), `overall_score`, `fine-grained_score`.
- **Load:** `load_dataset("openbmb/UltraFeedback")`

### 2. HelpSteer2
- **Source:** `nvidia/HelpSteer2`
- **Size:** 20,324 train + 1,038 validation rows, ~20 MB on disk
- **Columns:** `prompt`, `response`, `helpfulness`, `correctness`, `coherence`, `complexity`, `verbosity`
- **Why it matters:** Multi-aspect human ratings (0-4 scale) of LLM responses. Provides ground-truth human preference signals that can be compared against LLM evaluations.
- **Load:** `load_dataset("nvidia/HelpSteer2")`

### 3. MT-Bench Human Judgments
- **Source:** `lmsys/mt_bench_human_judgments`
- **Size:** 2,400 rows (gpt4_pair) + 3,355 rows (human), ~3 MB on disk
- **Splits:** `gpt4_pair` (GPT-4 as judge), `human` (human judges)
- **Columns:** `question_id`, `model_a`, `model_b`, `winner`, `judge`, `conversation_a`, `conversation_b`, `turn`
- **Why it matters:** Direct comparison of human vs GPT-4 judgments on the same model pairs. Enables analysis of where human and LLM preferences diverge.
- **Load:** `load_dataset("lmsys/mt_bench_human_judgments")`

### 4. Anthropic HH-RLHF
- **Source:** `Anthropic/hh-rlhf`
- **Size:** 160,800 train + 8,552 test rows, ~185 MB on disk
- **Columns:** `chosen`, `rejected`
- **Why it matters:** Human preference pairs (chosen vs rejected responses). Large-scale baseline for human preference patterns.
- **Load:** `load_dataset("Anthropic/hh-rlhf")`

### 5. Prism Alignment
- **Source:** `HannahRoseKirk/prism-alignment`
- **Configs downloaded:** `conversations` (8,011 rows), `utterances` (68,371 rows)
- **Size:** ~51 MB on disk
- **Conversations columns:** `conversation_id`, `user_id`, `conversation_type`, `opening_prompt`, `conversation_turns`, `performance_attributes`, `choice_attributes`, `open_feedback`, etc.
- **Utterances columns:** `utterance_id`, `conversation_id`, `user_id`, `turn`, `user_prompt`, `model_response`, `model_name`, `score`, `if_chosen`, etc.
- **Why it matters:** Diverse annotator preferences with per-annotator IDs, enabling analysis of individual preference variation and disagreement patterns.
- **Load:** `load_dataset("HannahRoseKirk/prism-alignment", "conversations")` or `"utterances"`

### 6. WildBench v2
- **Source:** `allenai/WildBench` (config: `v2`)
- **Size:** 1,024 rows (test), ~4 MB on disk
- **Columns:** `id`, `session_id`, `conversation_input`, `references`, `length`, `checklist`, `intent`, `primary_tag`, `secondary_tags`
- **Why it matters:** Real-world user queries with evaluation checklists. Useful for structured evaluation of LLM responses.
- **Load:** `load_dataset("allenai/WildBench", "v2")`

## Datasets Requiring Authentication

### Chatbot Arena / LMSYS-Chat-1M
- **Source:** `lmsys/chatbot_arena_conversations` or `lmsys/lmsys-chat-1m`
- **Status:** Gated dataset, requires HuggingFace authentication
- **Download instructions:**
  1. Create account at huggingface.co
  2. Accept dataset terms at https://huggingface.co/datasets/lmsys/chatbot_arena_conversations
  3. `huggingface-cli login`
  4. `load_dataset("lmsys/chatbot_arena_conversations")`
- **Why it matters:** Large-scale human pairwise preferences from real chatbot interactions.

### AlpacaFarm
- **Source:** `tatsu-lab/alpaca_farm`
- **Status:** Uses deprecated dataset script format, not loadable via standard `load_dataset`
- **Download instructions:** Check https://github.com/tatsu-lab/alpaca_farm for alternative download methods or manual data files.

## Directory Structure

```
datasets/
  .gitignore              # Excludes large binary files from git
  README.md               # This file
  ultrafeedback/
    sample.json           # First 100 rows
    full/                 # Full dataset (Arrow format, git-ignored)
  helpsteer2/
    sample.json
    full/
  mt_bench/
    sample.json
    full/
  hh_rlhf/
    sample.json
    full/
  prism/
    sample_conversations.json
    sample_utterances.json
    conversations/
    utterances/
  wildbench/
    sample.json
    full/
```

## Relevance to Hypothesis

The key datasets for testing our hypothesis are:

1. **UltraFeedback** -- Has multiple LLM evaluations per response. We can compute inter-LLM agreement and identify "outsider" responses that some LLMs rate poorly but others rate well.

2. **MT-Bench** -- Has both human AND GPT-4 judgments on the same content, enabling direct comparison of where humans and LLMs diverge.

3. **Prism** -- Has diverse annotator preferences with individual annotator IDs, enabling study of human preference disagreement patterns.

4. **HelpSteer2** -- Multi-dimensional human ratings provide fine-grained human preference signals.

The analysis pipeline should:
1. Use UltraFeedback to compute LLM-evaluator agreement/disagreement scores per response
2. Identify "artificial outsider" responses (high disagreement among LLM judges)
3. Cross-reference with human preference data from HelpSteer2/MT-Bench/Prism
4. Test whether LLM-disagreement responses correlate with higher human interest
