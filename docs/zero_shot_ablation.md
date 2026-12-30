# Zero-shot LLM ablation

This ablation removes the retrieved behavioral persona from the prompt while
keeping the target attributes, day of week, activity definitions, daily time
budget, feasibility rules, and response schema unchanged.

## Reported run

- Model: `glm-5.3-flash`
- Internal evaluation person-days: 200
- Candidates per person-day: 64
- Candidate requests: 12,800
- Output format: JSON with six out-of-home participation indicators and seven
  non-home/travel durations
- Feasibility constraint: all eight time-use components sum to 1,440 minutes
- Candidate aggregation: equal-weight empirical distribution
- Individual point prediction: minimum mean joint discrepancy among candidates,
  using equal participation and time-allocation weights

The repository contains only aggregate ablation summaries. It does not contain
target rows, candidate responses, identifiers, API caches, or request logs.

## Run with authorized data

Prepare a private target CSV that follows `configs/input_schema.json` and includes
`day_id`, `person_id`, `household_id`, the ten prediction attributes, and the
observed outcome columns required by the evaluator. Keep the file outside the
repository.

```bash
set ZHIPUAI_API_KEY=your_key_here
python src/ablation/run_zero_shot.py ^
  --input C:\private\validation_targets.csv ^
  --output-dir C:\private\zero_shot_output ^
  --workers 2

python src/evaluation/evaluate_zero_shot.py ^
  --targets C:\private\validation_targets.csv ^
  --candidates C:\private\zero_shot_output\zero_shot_candidates.csv ^
  --output-dir C:\private\zero_shot_metrics
```

The API client uses resumable SQLite caching and retries transient transport
failures. Do not commit the generated output directory, cache, logs, or API key.
`glm-5.3-flash` is a remote API model, so local GPU hardware does not accelerate
inference.
