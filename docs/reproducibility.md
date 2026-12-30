# Reproducibility protocol

1. Install the pinned Python dependencies.
2. Obtain the PSRC data through an authorized channel.
3. Prepare local input tables that satisfy `docs/input_schema.md`.
4. Set paths in a local configuration file outside the repository.
5. Run the proposed method and the baseline model scripts from their respective directories.
6. Run the numerical evaluation scripts in `src/evaluation`.
7. Compare the newly generated aggregate tables with the frozen tables in `results`.

The reported experiment used 200 reference adults, 1,147 reference person-days, 4,383 evaluation person-days, 64 retrieved personas per target person-day, and a loading temperature of 0.12. These values are recorded in `configs/method_parameters.json`.

The LLM model name and generation settings must be recorded with every new run. Do not overwrite frozen results without saving a separate run manifest containing the code revision, configuration, model name, and timestamp.

For the zero-shot ablation, use `src/ablation/run_zero_shot.py` with an
authorized private target table, then use `src/evaluation/evaluate_zero_shot.py`
for offline metrics. The released `results/ablation` files are aggregate
summaries from the completed 200-person-day ablation and contain no individual
records.
