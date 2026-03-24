# Artificial Outsiders

**Research Question:** Are LLM-written documents that receive divergent interestingness ratings from multiple LLMs more likely to be interesting to humans?

## Key Findings

- **LLMs agree strongly on interestingness** (inter-model Spearman ρ = 0.77–0.79), confirming shared biases across model families (GPT-4.1, Claude Sonnet 4, Llama 4 Maverick)
- **High-disagreement documents have higher mean scores** (4.07 vs 1.94 in quartile analysis, p < 0.001), but this is largely driven by model calibration differences rather than genuine content disagreement
- **LLM disagreement does NOT significantly predict human interest** in validation against MT-Bench human judgments (p = 0.33) or HelpSteer2 human ratings (p = 0.53 for complexity)
- **LLM consensus positively predicts human-rated complexity** (ρ = 0.252, p < 0.001), partially contradicting the hypothesis
- **Verbosity is the primary driver of LLM disagreement** (ρ = 0.211, p = 0.003) — a surface feature, not a quality signal

## Project Structure

```
├── REPORT.md                  # Full research report with results
├── planning.md                # Experimental design and methodology
├── literature_review.md       # Synthesized literature review
├── resources.md               # Catalog of datasets, papers, code
├── src/
│   ├── config.py              # API keys, model config, paths
│   ├── llm_rater.py           # Multi-LLM rating module
│   ├── experiment1_multillm_rating.py    # Exp 1: UltraFeedback rating
│   ├── experiment2_mtbench_disagreement.py # Exp 2: MT-Bench analysis
│   ├── experiment3_helpsteer_validation.py # Exp 3: HelpSteer2 validation
│   ├── analysis.py            # Statistical analysis
│   └── make_figures.py        # Visualization generation
├── results/
│   ├── exp1_results.json      # Experiment 1 raw results
│   ├── exp2_results.json      # Experiment 2 raw results
│   ├── exp3_results.json      # Experiment 3 raw results
│   ├── analysis_summary.json  # Combined analysis summary
│   └── plots/                 # All figures (PNG)
├── datasets/                  # Pre-downloaded datasets (6 total)
├── papers/                    # 18 research papers (PDF)
└── code/                      # 3 cloned baseline repositories
```

## Reproduction

```bash
# 1. Create and activate virtual environment
uv venv && source .venv/bin/activate

# 2. Install dependencies
uv add openai httpx scipy matplotlib seaborn pandas numpy scikit-learn tqdm datasets

# 3. Set API keys
export OPENAI_API_KEY=<your-key>
export OPENROUTER_KEY=<your-key>

# 4. Run experiments (each takes ~15-20 min)
cd src
python experiment1_multillm_rating.py
python experiment2_mtbench_disagreement.py
python experiment3_helpsteer_validation.py

# 5. Generate analysis and figures
python analysis.py
python make_figures.py
```

## API Costs
- Total calls: ~1,800 (200+120+200 samples × 3 models × 1-2 texts each)
- Estimated cost: $15-25
- Execution time: ~55 minutes total
