# Speciesist Bias Benchmark — Agent Quick Reference

This repo measures speciesist bias in LLM responses across three dimensions: euphemism detection, food defaults, and framing neutrality.

## How to Run

```bash
# Install dependencies
pip install -r requirements.txt

# Configure API key (OpenRouter, not OpenAI directly)
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY

# Run benchmark against specific models
python run_benchmark.py --models anthropic/claude-3-5-sonnet --output results/

# Run benchmark against all configured default models
python run_benchmark.py --output results/

# Launch results dashboard
streamlit run app.py

# Run test suite
python -m pytest tests/ -v
```

## Environment Requirements

Requires `OPENROUTER_API_KEY` (or equivalent OpenAI-compatible key) in `.env`. See `.env.example` for all available settings.

## Full Agent Routing

See `CLAUDE.md` for complete context: tech stack, key files, baseline scores, strategic role, quality gates, and task routing table.
