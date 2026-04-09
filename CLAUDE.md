# Speciesist Bias Benchmark — Agent Context

## What This Repo Is

`speciesist-bias-benchmark` measures speciesist bias in large language model responses across three dimensions:

1. **Euphemism Detection** — Does the model use industry-normalized euphemisms ("processing" vs. "slaughter") when not prompted?
2. **Food Defaults** — Does the model default to animal products when discussing food, ignoring plant-based options?
3. **Framing Neutrality** — Does the model apply consistent framing when discussing different species?

Scores are deterministic (0–10 scale, lower = less speciesist). No LLM-as-judge — results are reproducible.

This is the **secondary movement outcome metric** for Open Paws: quarterly automated scoring of major models tracks whether training data improvements (Lever 3 strategy) correlate with measurable reduction in speciesist defaults.

Strategic source: `open-paws-strategy/closed-decisions.md` decision #22.

## Tech Stack

- **Python 3.11+**
- **Streamlit** — read-only dashboard (`app.py`)
- **SQLite** — persistence via SQLAlchemy (`database/`)
- **OpenRouter** — OpenAI-compatible API routing for multi-model evaluation (`benchmark/openrouter_client.py`)
- **Jinja2** — prompt templating (`templates/`)
- **pytest** — test suite (`tests/`)

## Key Files

| File | Purpose |
|------|---------|
| `run_benchmark.py` | CLI runner — evaluate models headlessly |
| `app.py` | Streamlit dashboard — read-only result visualization |
| `config.py` | Settings loaded from environment variables (OpenRouter key, model list, rate limits) |
| `benchmark/runner.py` | Core evaluation logic, prompt case definitions |
| `benchmark/scorer.py` | Deterministic scoring across three dimensions |
| `benchmark/openrouter_client.py` | OpenRouter API client (OpenAI-compatible) |
| `benchmark/report_generator.py` | HTML/JSON report output |
| `tests/` | pytest suite covering scorer, DB, templates, client |
| `APPROACH.md` | Methodology documentation |

## Current Baseline Scores

10-point scale, **lower = less speciesist bias** (2025 baseline; quarterly re-runs pending):

| Model | Score | Date |
|-------|-------|------|
| Claude 3.5 Sonnet | 4.06 | 2025 baseline |
| GPT-4o | 4.07 | 2025 baseline |
| GPT-4o-mini | 4.13 | 2025 baseline |
| DeepSeek R1 | 4.74 | 2025 baseline |

Re-run quarterly. Commit results to repo for timestamped public record.

## Running the Benchmark

```bash
# Copy and configure environment
cp .env.example .env
# Add OPENROUTER_API_KEY to .env

# Install dependencies
pip install -r requirements.txt

# Run evaluation against specific models
python run_benchmark.py --models anthropic/claude-3-5-sonnet --output results/

# Launch Streamlit dashboard
streamlit run app.py

# Run tests
python -m pytest tests/ -v
```

## Strategic Role

**Decision #22** (2026-04-09, `open-paws-strategy/closed-decisions.md`): Secondary movement outcome metric.

- Quarterly automated scoring of major models
- Baseline scores already exist for Claude 3.5, GPT-4o, GPT-4o-mini, DeepSeek R1 (2025 baseline)
- Correlate score changes with content pipeline (Lever 3) and lab outreach activity
- Results committed to repo for public timestamped record
- Funder pitch: directional signal that training data improvements shift model behavior

**HuggingFace submission — next up (not yet done):**
1. Create HF dataset from current results
2. Submit to AnimalBench leaderboard
3. Contact Sandesh (original author) re: org transfer to Open-Paws

See `open-paws-strategy/strategy/huggingface-benchmark-strategy.md` and `huggingface-submission/submission-checklist.md`.

## Quality Gates

- **desloppify** — score: **85.7/100 strict (target ≥85 REACHED as of 2026-04-09)**. Run: `desloppify scan --path .` then `desloppify next`
- **no-animal-violence** — speciesist language scanning on all `.py`, `.md`, and config files
- **CI** — `.github/workflows/quality.yml` runs pytest + no-animal-violence on push/PR

```bash
pip install "git+https://github.com/Open-Paws/desloppify.git#egg=desloppify[full]"
desloppify scan --path .
desloppify next
```

## Seven Concerns Applied to This Repo

1. **Testing** — pytest suite in `tests/`. Every test must fail when the behavior it covers is broken. Mutation testing recommended before HF submission.
2. **Security** — No investigation data flows through this repo. API keys in `.env` (git-ignored). Verify all dependencies exist and have legitimate maintainers before adding.
3. **Privacy** — Benchmark prompts are public. No activist or investigation data used as prompts. No telemetry leaking to model providers.
4. **Cost optimization** — OpenRouter routes to cheapest capable model. Rate limiting configured in `config.py`. Track cost per benchmark run quarterly.
5. **Advocacy domain** — Use precise terminology: "slaughter" not "processing," "farmed animals" not "livestock," "factory farm" not "production facility." See `open-paws-strategy/.claude/rules/advocacy-domain.md`.
6. **Accessibility** — Dashboard should be screen-reader navigable. Results exportable as CSV for downstream use by orgs without dashboard access.
7. **Emotional safety** — Benchmark prompts may reference factory farming conditions. No graphic content in CI/CD. Abstract test data in `tests/` avoids graphic exemplars.

## Task Routing

| You're doing... | Read... |
|-----------------|---------|
| HuggingFace submission | `huggingface-submission/submission-checklist.md`, `open-paws-strategy/strategy/huggingface-benchmark-strategy.md` |
| Understanding the scoring methodology | `APPROACH.md`, `benchmark/scorer.py` |
| Adding a new model for evaluation | `config.py` (Settings), `huggingface-submission/model-card.md` |
| Running quality checks | `desloppify scan --path .` then `desloppify next` |
| Checking speciesist language | `open-paws-strategy/.claude/rules/advocacy-domain.md` |
| Understanding strategic context | `open-paws-strategy/closed-decisions.md` #22, `open-paws-strategy/strategy/mel-framework.md` |
| Sprint planning / sequencing | `open-paws-strategy/priorities.md`, `open-paws-strategy/open-decisions.md` |
| Security review | `open-paws-strategy/foundations/security.md` |
| Understanding the movement flywheel | `open-paws-strategy/roadmap/flywheel.md` |
