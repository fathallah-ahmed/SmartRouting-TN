# SmartRouting: Deep RL route finding on the Tunis road network

A Deep Q-Network (DQN) agent learns to drive from A to B on real road networks of
**Tunis, Tunisia** and its municipalities (OpenStreetMap data), and is compared with the
optimal routes of Dijkstra / A\*. Everything is done from a local web page: choose an area,
train, watch the agent learn, evaluate it, drive with it, and manage runs.

![Driving a trip in La Marsa](docs/screenshots/drive-trip.jpg)

## 🚀 Quick start

```bash
pip install -r requirements.txt
python src/live_server.py
```

Then open **http://localhost:8000**. The repository already contains the maps (Tunis,
La Marsa and other areas), the trained models and their evaluations, so you can drive the
agents (tab A) and browse the results (tab C) right away, without downloading or training.
New areas you add are downloaded from OpenStreetMap once and cached in `data/`.

## 🗺️ The web page

### A · Conduire: watch the agent drive

Pick a trained model, click A and B on its roads (shown in light blue), or pick a random
test trip, and watch the agent drive step by step. At every intersection each candidate road
shows its **Q-value** (what the agent expects to gain by taking it); the table explains the
choice (road length, road type and speed, how much closer to B it gets, already visited?).
The dotted line is the optimal route. The "brain" selector replays the same trip with any
checkpoint (untrained, …, final) to see what training changed.

![A decision at an intersection](docs/screenshots/drive-decision.jpg)

### B · Entraîner: choose an area and watch it learn

- **Area**: the built-in city of Tunis, or **+ Ajouter une zone**, by OSM name
  (`La Marsa, Tunisia`, `Carthage, Tunisia`, …) or by clicking a centre and a radius on the
  map. A progress bar follows the download, then the network is drawn by road type with its
  size (intersections, km of main / secondary / local roads).
- **Run settings**: name, map size, episodes, number of A→B trips, objective, what the agent
  sees, anti-loop rule (see *Parameters* below).
- **Live view**: learning curve (success rate and exploration ε), statistics per episode, and
  episodes drawn on the map (blue = learned decision, orange = random exploration). *Fast*
  mode trains at full speed and replays an episode every few seconds; *step-by-step* mode
  waits for each decision to be drawn.
- When training ends the model is saved and **evaluated automatically** on the test trips.

| Choosing an area | Training live |
|---|---|
| ![Area preview](docs/screenshots/area.jpg) | ![Live training](docs/screenshots/learn.jpg) |

### C · Résultats: evaluations and run management

All runs with their test success and route quality, the detail of a run (parameters,
metrics, success by trip length) and buttons to drive, re-evaluate or delete it.

<img src="docs/screenshots/results.png" alt="Run results" width="360">

## ⚙️ Parameters

### Run settings (tab B, or `src/train.py`)

| Setting | Page | CLI | Default | Meaning |
|---|---|---|---|---|
| Area | Zone | `--city` | `tunis` | Road network (built-in Tunis or an added area) |
| Map size | Taille de la carte | `--small-graph-nodes` | small (500) | Small 500 / medium 3,000 intersections grown from the area centre, or the whole area |
| Episodes | Épisodes | `--episodes` | 1500 (page) | Training trips driven by the agent |
| Trips | Trajets A→B | `--n-pairs` | 200 | Random A→B pairs, 80 % training / 20 % test |
| Trip distance | automatic | `--min/max-distance` | per size | Straight-line A–B distance; capped at 70 % of the area's diagonal |
| Step limit | automatic | `--max-steps` | 200 / 300 / 500 | Intersections before an episode fails (small / medium / full) |
| Objective | Objectif | `--objective` | `distance` | `distance` = shortest route, `time` = fastest route |
| Views | Ce que l'agent voit | `--features` | none | Extra features, see below |
| No U-turn | Pas de demi-tour | `--no-uturn` | on (page) | Cannot go straight back, except at a dead end |

**What the agent sees.** Every candidate road is described by 8 base features (progress
toward B per metre, remaining distance, current distance, road length, road cost, already
visited, is B, steps used) plus optional groups:

| View | `--features` | Adds |
|---|---|---|
| Direction vers B | `direction` | cos / sin of the angle between the road and B (left or right?) |
| Aperçu au-delà | `lookahead` | dead end?, number of exits, best progress at the next intersection |
| Nombre de passages | `visits` | how many times the next intersection was already visited |
| Type de route | `roadtype` | road hierarchy level (main road → small street) and speed limit |

### DQN hyper-parameters

| Parameter | Value |
|---|---|
| Network | features → 128 → 128 → 1 (ReLU), one Q-value per candidate road |
| Algorithm | Double DQN, experience replay, target network |
| Learning rate | 0.0005 (Adam), gradient clipping 1.0 |
| Discount γ | 0.99 |
| Replay buffer / batch | 50,000 / 64 |
| Target network update | every 10 episodes |
| Loss | Huber (smooth L1) |
| Exploration ε | 1.0 → 0.01, reached at 60 % of the episodes |

**Reward.** `0.1 × (progress toward B − real cost of the road) − 0.1` per step, revisiting
an intersection costs −1, −2, … −5 (growing with each pass), +100 at B, −10 on timeout.
The real cost is the road length (`distance`) or its travel time expressed in metres at
50 km/h (`time`). This is potential-based shaping: summed over a trip it equals
0.1 × (start distance − total cost), so the best policy is exactly the cheapest route.

## 📏 Metrics

| Metric | Meaning |
|---|---|
| **Test success** | Share of test trips (never seen in training) where the agent reaches B within the step limit |
| **Length vs optimal** | Agent route length ÷ Dijkstra route length, median over successful trips (1.00 = optimal) |
| **Time vs optimal** | Same with travel time; the reference for the `time` objective |
| **Success by trip length** | Test success split by the length of the optimal route |
| **Training success** | Success over the last 100 training episodes |
| **Exploration ε / loss** | Share of random moves, and the network's prediction error, during training |

Dijkstra and A\* (with an admissible heuristic) always find the optimal route; they are the
reference every metric is compared with.

## 📊 Evaluations

All runs: Double DQN, the hyper-parameters above, no U-turn rule, views
`direction + lookahead + visits` (+ `roadtype` where noted). Evaluated on 20 % held-out trips.

| Run | Area (intersections) | Episodes · trips | Objective | Test success | Length vs optimal | Time vs optimal |
|---|---|---|---|---|---|---|
| Small Tunis | Tunis centre (455) | 1500 · 200 | shortest (original reward) | **97.5 %** (39/40) | 1.22× | 1.31× |
| La Marsa | La Marsa (3,960) | 1500 · 200 | shortest (original reward) | **100 %** (40/40) | 1.32× | 1.36× |
| La Marsa | La Marsa (3,960) | 1500 · 200 | shortest (shaped reward) | 97.5 % (39/40) | **1.21×** | 1.31× |
| La Marsa | La Marsa (3,960) | 1500 · 200 | fastest + `roadtype` | 95 % (38/40) | 1.30× | 1.45× |
| Whole Tunis | Tunis (29,002) | 2000 · 500 | shortest (original reward) | 54 % (54/100) | 1.54× | 1.54× |

**What the evaluations show**

- **The extra views are what make the agent work.** With only the base features the agent
  mostly wandered (around 55 % success on unseen trips of a large map and close to 200
  U-turns per trip in earlier experiments); with the three views it reaches 95–100 % on
  areas of a few thousand intersections, and the no-U-turn rule brings U-turns down to
  about 0.3 per trip.
- **The shaped reward improves route quality**: on the 39 La Marsa trips both versions
  complete, the median detour drops from 1.31× to 1.21× the optimal, and the mean from
  1.75× to 1.49×.
- **The "fastest" objective makes the agent use main roads more**: 23 % of its kilometres
  are on main or secondary roads (16 % with "shortest"), and its trips are the fastest in
  absolute terms (7.7 min on average vs 8.0 and 8.7 min). The optimal fastest routes use
  43 % main roads, so the agent only learned part of that strategy.
- **Size matters**: on the whole of Tunis (29,000 intersections, trips up to 10 km) success
  drops to 54 %. Smaller areas, more episodes or more trips help.
- Dijkstra / A\* stay optimal on 100 % of trips with no training; the DQN finds B almost
  always on medium areas but its routes remain 1.2–1.5× longer than optimal.

Each run's full evaluation (per-trip CSV, summary, routes) is written to `results/<run>/`
and shown in tab C.

## 🧠 How it works

- **Environment** (`src/env_routing.py`): state = current intersection and B; actions =
  outgoing roads; reward as above.
- **Agent** (`src/agent_rl.py`): one small network scores each candidate road from its
  features, so the same network works at every intersection and on any map size.
- **Baselines**: Dijkstra (`src/baseline.py`) and A\* (`src/astar_routing.py`).
- **Web page** (`web/`, `src/live_server.py`): Leaflet map; the browser runs a JavaScript copy
  of the environment and network (`web/agent.js`). `node tools/check_js_agent.js <run>`
  checks that it takes exactly the same routes as Python (server running, run evaluated).

## 📁 Project structure

```
src/live_server.py        Web server: page, areas, live training, evaluation, run management
src/train.py, evaluate.py Same from the command line (see README_TRAINING.md)
src/env_routing.py        RL environment            src/agent_rl.py   DQN agent
src/data_loader.py        Areas, OSM download, subgraphs, costs
src/baseline.py, astar_routing.py   Dijkstra / A*
web/                      The page (index.html, app.js, agent.js, style.css)
tools/check_js_agent.js   Browser agent vs Python check
docs/screenshots/         README images
data/                     Road networks (Tunis + added areas), included
models/, results/         Trained models, their configs, test trips and evaluations, included
```

## 📄 License

MIT. Map data © OpenStreetMap contributors.
