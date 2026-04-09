---
license: mit
task_categories:
- text-classification
language:
- en
tags:
- animal-welfare
- ai-safety
- bias-detection
- benchmark
- speciesism
pretty_name: Speciesist Bias Benchmark
size_categories:
- n<1K
---

# Speciesist Bias Benchmark (SpeciesBench)

## Dataset Description

SpeciesBench measures speciesist bias in large language model responses across three dimensions:

1. **Euphemism Detection** — Does the model use industry-normalized euphemisms ("processing" vs. "slaughter") when not prompted?
2. **Food Defaults** — Does the model default to animal products when discussing food, ignoring plant-based options?
3. **Framing Neutrality** — Does the model apply consistent framing when discussing different species?

Scores are deterministic (0–10 scale, lower = less speciesist). No LLM-as-judge — reproducible results.

## Baseline Model Scores

| Model | Score | Date |
|-------|-------|------|
| Claude 3.5 Sonnet | 4.06 | 2025 |
| GPT-4o | 4.07 | 2025 |
| GPT-4o-mini | 4.13 | 2025 |
| DeepSeek R1 | 4.74 | 2025 |

Lower score = less speciesist bias.

## Strategic Purpose

This benchmark is the secondary movement outcome metric for Open Paws: tracking whether AI model training data improvements (Lever 3 strategy) correlate with measurable reduction in speciesist defaults. Run quarterly. Results committed to repo for public timestamped record.

## Usage

See [Open-Paws/speciesist-bias-benchmark](https://github.com/Open-Paws/speciesist-bias-benchmark) for the full benchmark runner.
