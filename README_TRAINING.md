# Training from the command line (optional)

Everything below can be done from the web page (`python src/live_server.py`, tab B).
The command line is there for scripting. Both write the same files, so runs made either way
appear in the page.

## Train and evaluate

```bash
python src/train.py --features direction,lookahead,visits --no-uturn --episodes 1500 \
    --log-dir results/my_run --model-dir models/my_run
python src/evaluate.py --log-dir results/my_run --model-path models/my_run/final_model.pth \
    --output results/my_run/evaluation_results.csv
```

`evaluate.py` reads `train_config.json` from the log dir, so it rebuilds the same graph,
features and rules used in training.

## Options

| Option | Default | Notes |
|---|---|---|
| `--small-graph-nodes` | 500 | Map size, grown from downtown Tunis (largest strongly connected part kept). Larger than the map = whole map (~29,000) |
| `--n-pairs` | 200 | A→B trips, split 80 % train / 20 % test |
| `--min-distance` / `--max-distance` | 300 / 2000 m | Straight-line distance between A and B |
| `--episodes` | 3000 | |
| `--max-steps` | 200 | Steps (intersections) before an episode times out |
| `--city` | tunis | Area id (built-in `tunis`, or an area added from the page, e.g. `la_marsa`) |
| `--objective` | distance | `distance` (shortest route) or `time` (fastest route, favours main roads) |
| `--features` | none | Extra views: `direction`, `lookahead`, `visits`, `roadtype` (comma-separated) |
| `--no-uturn` | off | Forbid going straight back, except at dead ends |
| `--epsilon-decay` | auto | Reaches `--epsilon-end` at 60 % of the episodes |
| `--learning-rate` | 0.0005 | |
| `--hidden-dim` | 128 | |

The web page uses these map sizes: small 500 nodes (300–2000 m, 200 steps), medium 3,000
(500–4000 m, 300 steps), full (1–10 km, 500 steps).

## What the agent sees

8 base features per candidate road (progress toward B per metre, remaining distance, current
distance, road length, edge cost, already visited, is B, steps used), plus the optional groups:

| Group | Adds | Helps with |
|---|---|---|
| `direction` | cos/sin of the angle between the road and B | choosing turns |
| `lookahead` | dead end?, number of exits, best progress at the next intersection | dead ends, mazes |
| `visits` | how many times the next node was already visited | loops |
| `roadtype` | road hierarchy level and speed limit | preferring main roads (with `--objective time`) |

The choice is saved in the config and in the model, so evaluation and the page use it
automatically.

## Output

- `models/<run>/`: `checkpoint_ep*.pth`, `final_model.pth`
- `results/<run>/`: `train_config.json`, `train_test_splits.json`, `training_metrics.json`,
  `training_curves.png` (command line), `evaluation_results.csv`, `_summary.json`, `_paths.json`
