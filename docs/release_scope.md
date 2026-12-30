# Code release scope

This release includes model implementation, numerical evaluation code, fixed settings, and aggregate result tables.

The zero-shot ablation runner and its aggregate metrics are included under
`src/ablation`, `src/evaluation/evaluate_zero_shot.py`, and `results/ablation`.

Excluded materials are raw and processed survey data, person-level records, donor lists, identifiers, LLM caches, request logs, figures, plotting scripts, LaTeX sources, and temporary build files.

The aggregate CSV files were selected because they contain model-, activity-, or subgroup-level summaries. Before publication, run `python scripts/verify_release.py` and inspect the reported file list manually.

The public package contains no API key. API calls require a local environment
variable and authorized access to the survey inputs.
