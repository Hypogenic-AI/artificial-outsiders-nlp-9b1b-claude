"""Configuration for the Artificial Outsiders experiments."""
import os
import random
import numpy as np

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

# API configuration
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
OPENROUTER_KEY = os.environ.get("OPENROUTER_KEY")

# Models for multi-LLM panel (3 diverse model families)
LLM_PANEL = {
    "gpt4": {
        "provider": "openai",
        "model": "gpt-4.1",
    },
    "claude": {
        "provider": "openrouter",
        "model": "anthropic/claude-sonnet-4",
    },
    "llama4": {
        "provider": "openrouter",
        "model": "meta-llama/llama-4-maverick",
    },
}

# Rating prompt template
INTERESTINGNESS_PROMPT = """You are evaluating a piece of text for how INTERESTING it is to a general human reader.

Rate the following text on a scale of 1-10 for interestingness, where:
1 = Extremely boring, generic, formulaic
5 = Moderately interesting, some engaging elements
10 = Extremely interesting, novel, thought-provoking, captivating

Consider these factors:
- Novelty: Does it present fresh ideas or perspectives?
- Engagement: Does it capture and hold attention?
- Insight: Does it provide genuine understanding or revelation?
- Creativity: Is the expression or approach unconventional?
- Depth: Does it go beyond surface-level treatment?

TEXT TO EVALUATE:
---
{text}
---

Respond with ONLY a JSON object in this exact format:
{{"score": <integer 1-10>, "brief_reason": "<one sentence explanation>"}}"""

# Paths - use absolute paths from project root
PROJECT_ROOT = "/workspaces/artificial-outsiders-nlp-9b1b-claude"
DATA_DIR = f"{PROJECT_ROOT}/datasets"
RESULTS_DIR = f"{PROJECT_ROOT}/results"
PLOTS_DIR = f"{PROJECT_ROOT}/results/plots"
