# Daily Activity Participation and Time Allocation Using Large Language Models

This repository contains the implementation of the persona-based LLM framework, the comparison models, numerical evaluation routines, and the aggregated results reported in the paper.

The PSRC survey data, person-level records, donor identities, LLM response caches, and plotting code are intentionally excluded. The repository is therefore a method-and-results release. Researchers with authorized access to the survey data can prepare input tables according to `docs/input_schema.md`.

## Repository contents

- `src/proposed` contains the Gower-retrieval, persona-based behavioral simulation, predictive-distribution, and individual/aggregate prediction implementation.
- `src/ablation` contains the zero-shot GLM ablation runner. It uses the same feasible-outcome schema while removing the donor-persona conditioning.
- `src/baselines` contains the MDCEV, KNN, MLP, and CVAE implementations used for comparison.
- `src/evaluation` contains numerical metric and subgroup-analysis code, including the zero-shot candidate evaluator. It does not contain plotting routines.
- `configs` records the fixed model and evaluation settings used in the reported experiments.
- `results` contains aggregate tables and sensitivity summaries. It contains no person-day records.
- `docs` describes the input schema, release scope, and reproducibility protocol.

## Environment

The reference environment is listed in `requirements-lock.txt`. A virtual environment is recommended.

```bash
python -m venv .venv
# Windows: .venv\\Scripts\\activate
# Linux/macOS: source .venv/bin/activate
pip install -r requirements-lock.txt
```

## Data access

The original PSRC data are not redistributed in this repository. The data owner’s access conditions apply. After authorized access, prepare the required tables using the schema in `docs/input_schema.md` and update the input paths in the relevant configuration file.

## LLM configuration

The proposed method uses `glm-5.3-flash` in the reported experiment. API access is optional and is never invoked by default. Set the key through an environment variable when an authorized user chooses to run the LLM component.

```bash
copy .env.example .env
# edit .env locally and never commit it
```

Do not place a real key in source code, configuration files, logs, or result files.

## Zero-shot ablation

The completed zero-shot ablation used 200 internal evaluation person-days and 64
candidate outcomes per person-day with `glm-5.3-flash`. The released summary files
are in `results/ablation`. Candidate-level responses and person-level identifiers
are excluded. Authorized users can reproduce the run with
`src/ablation/run_zero_shot.py` and evaluate a private candidate file with
`src/evaluation/evaluate_zero_shot.py`.

## Results

The `results` directory contains the frozen aggregate values used in the manuscript, including individual metrics, aggregate estimation metrics, subgroup summaries, bootstrap intervals, and sensitivity-analysis tables. These files are provided for inspection and citation. They do not expose person-level predictions or survey records.

## Reproducibility note

Full reruns require authorized access to the PSRC data and the corresponding persona inputs. The repository provides the method implementation and the documented input contract. It does not claim that the full paper experiment can be run from the repository alone.

## Citation

Please cite the accompanying paper when using this code or the reported aggregate results.
