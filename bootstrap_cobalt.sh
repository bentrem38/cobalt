#!/usr/bin/env bash
# Bootstrap the COBALT repo skeleton.
# Run from inside the freshly cloned (empty) repo:  bash bootstrap_cobalt.sh
set -euo pipefail

# ---------- folders ----------
mkdir -p cobalt/reader cobalt/settings cobalt/selection cobalt/assistant \
         eval data/raw data/synthetic data/processed \
         configs scripts tests outputs checkpoints third_party

touch data/raw/.gitkeep data/synthetic/.gitkeep data/processed/.gitkeep \
      outputs/.gitkeep checkpoints/.gitkeep

# ---------- package stubs ----------
cat > cobalt/__init__.py <<'EOF'
"""COBALT: Concept Bottlenecks for Anchoring-Resistant LLM Tailoring."""
EOF

cat > cobalt/reader/__init__.py <<'EOF'
"""Preference reader: small trained encoder that maps a user message to named
preference concepts (what, how, where/task, until/duration)."""
EOF

cat > cobalt/settings/__init__.py <<'EOF'
"""Settings store: per-task and global preference values, plus session-only
settings. Human-readable and editable."""
EOF

cat > cobalt/selection/__init__.py <<'EOF'
"""Selection step: picks which settings reach the assistant for the current
task. On conflict, the most specific setting wins."""
EOF

cat > cobalt/assistant/__init__.py <<'EOF'
"""Wrapper around an unchanged assistant LLM. Builds the prompt from the
selected settings, ordinary fact memory, and the new message."""
EOF

cat > eval/__init__.py <<'EOF'
"""Evaluation: Format Validity Score (FVS), Format Leak Rate (FLR),
Format Update Rate (FUR)."""
EOF

# ---------- config ----------
cat > configs/default.yaml <<'EOF'
tasks: [tutoring, email, paper_editing]
concepts: [length, structure, formality, depth]
reader:
  encoder: sentence-transformers/all-MiniLM-L6-v2
  lr: 1.0e-3
  batch_size: 32
  epochs: 10
assistant:
  base_url: ${OPENAI_BASE_URL}
  model: llama3.1:8b
seed: 0
EOF

# ---------- env + deps ----------
cat > requirements.txt <<'EOF'
# Install torch separately first (see setup steps), then: pip install -r requirements.txt
transformers
sentence-transformers
datasets
numpy
pandas
scikit-learn
pyyaml
tqdm
openai
python-dotenv
matplotlib
pytest
EOF

cat > .env.example <<'EOF'
# Copy to .env (never commit .env).
# Point the OpenAI client at a local OpenAI-compatible server, e.g. Ollama:
OPENAI_BASE_URL=http://localhost:11434/v1
OPENAI_API_KEY=local
# Keep Hugging Face downloads in one place to protect home quota:
HF_HOME=~/hf_cache
EOF

cat > .gitignore <<'EOF'
# Python
__pycache__/
*.py[cod]
*.egg-info/
.venv/
.ipynb_checkpoints/

# Secrets
.env

# Data, models, outputs (too large for git; share via lab storage)
data/raw/*
data/processed/*
!data/**/.gitkeep
checkpoints/*
!checkpoints/.gitkeep
outputs/*
!outputs/.gitkeep
*.pt
*.bin
*.safetensors
*.gguf
wandb/
hf_cache/

# Editors / OS
.vscode/
.DS_Store
EOF

cat > pyproject.toml <<'EOF'
[project]
name = "cobalt"
version = "0.1.0"
requires-python = ">=3.11"

[tool.setuptools.packages.find]
include = ["cobalt*", "eval*"]
EOF

echo "Skeleton created. Next: git add -A && git commit -m 'Initial COBALT skeleton' && git push"
