# modelling/notebooks/

Exploration notebooks (use Marimo if possible), numbered in order. When several people edit them, conflicts will happen. A per-person prefix (`p1_`, `p2_`) keeps one person from overwriting another's work.

```
1_data_preparation/
2_exploratory_data_analysis/
3_model_training_and_evaluation/
```

## Rules

- Clean up a notebook so it can become a script before it joins the pipeline.
- Keep parameters (paths, thresholds) at the top, as in the course example.
- Once the script exists in `../src/scripts/`, the notebook stays as documentation and is no longer the source of truth.

## To do

- [ ] Species notebook: compare the candidate teachers and students (accuracy, abstention, size, latency).
- [ ] Counting notebook: error against threshold for the fine-tuned detector.
- [ ] Comparison notebook: teacher, student alone and distilled student (size, latency, accuracy, abstention).
