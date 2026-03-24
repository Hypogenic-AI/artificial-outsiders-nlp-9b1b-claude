# Cloned Repositories

## 1. Correlated Errors in LLMs
- **URL:** https://github.com/nikhgarg/llm_correlated_errors_public
- **Location:** `code/correlated_errors/`
- **Purpose:** Analysis code for measuring pairwise error correlation across 350+ LLMs
- **Key files:** `notebooks/` (analysis), `scripts/` (data processing), `data/` (precomputed results)
- **Dependencies:** See `requirements.txt`
- **Relevance:** Provides methodology for computing inter-model agreement/correlation that can be adapted for measuring inter-LLM agreement on interestingness ratings

## 2. Arena Hard
- **URL:** https://github.com/lm-sys/arena-hard
- **Location:** `code/arena_hard/`
- **Purpose:** LLM evaluation framework used in Chatbot Arena benchmarks
- **Key files:** `gen_answer.py` (generate model responses), `gen_judgment.py` (generate LLM judgments), `show_result.py` (compute results)
- **Dependencies:** See `requirements.txt`
- **Relevance:** Framework for running multi-model evaluation pipelines; can be adapted for generating and judging documents with multiple LLMs

## 3. One Fish Two Fish (Alignment & Diversity)
- **URL:** https://github.com/skmur/onefish-twofish
- **Location:** `code/onefish_twofish/`
- **Purpose:** Measuring conceptual diversity in aligned vs. non-aligned LLMs
- **Key files:** `src/` (core code), `analysis/` (statistical analysis), `input-data/` (stimuli)
- **Dependencies:** See `requirements.txt`
- **Relevance:** Provides diversity measurement methodology (Shannon entropy, CRP clustering) applicable to measuring diversity of LLM interestingness judgments
