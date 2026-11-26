"""
Live visualization server for the DQN routing agent.

    python src/live_server.py          then open http://localhost:8000

Two modes in one page (web/):
  A. Drive live   - click A and B on the map; the agent (run in the browser with the
                    exported network weights) drives step by step, showing its Q-values.
  B. Learn live   - start a training run from the page and watch episodes, decisions and
                    learning curves stream in real time (Server-Sent Events).

Standard library HTTP server only; no extra dependencies beyond the project's own.
"""

import argparse
import glob
import json
import os
import queue
import random
import re
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import (CITIES, add_area, build_graph_from_config, city_cache_path,  # noqa: E402
                         delete_area, get_random_node_pairs, load_city_graph, network_stats,
                         project_path, road_class, split_train_test)
from env_routing import ROAD_LEVEL, RoutingEnv  # noqa: E402
from agent_rl import DQNAgent  # noqa: E402
import evaluate as evaluate_mod  # noqa: E402

WEB_DIR = project_path('web')
RUN_NAME_RE = re.compile(r'^[A-Za-z0-9_-]{1,40}$')


def run_dirs(name):
    """results/<name> and models/<name> for a validated run name."""
    if not RUN_NAME_RE.match(name or ''):
        raise ValueError('nom de run invalide (lettres, chiffres, _ et - uniquement, 40 max)')
    return project_path('results', name), project_path('models', name)

# Map sizes for live training (same as the documented train.py commands); any city in CITIES
MAP_SIZES = {
    'small': dict(small_graph_nodes=500, min_distance=300, max_distance=2000, max_steps=200),
    'medium': dict(small_graph_nodes=3000, min_distance=500, max_distance=4000, max_steps=300),
    'full': dict(small_graph_nodes=100000, min_distance=1000, max_distance=10000, max_steps=500),
}


# ----------------------------------------------------------------------------- graphs

_graph_cache = {}  # key -> (G, env, graph_json)
_cache_lock = threading.Lock()


def graph_key(cfg):
    return (cfg.get('city') or 'tunis', cfg['small_graph_nodes'], cfg['seed'], cfg['distance_weight'],
            cfg['time_weight'], cfg['quality_weight'], cfg['max_steps'])


def get_graph(cfg):
    """Build (once) the same graph train.py builds for this config."""
    key = graph_key(cfg)
    with _cache_lock:
        if key not in _graph_cache:
            G = build_graph_from_config(cfg)
            env = RoutingEnv(G, max_steps=cfg['max_steps'])  # node order only; features/rules per model
            _graph_cache[key] = (G, env, graph_to_json(G, env))
        return _graph_cache[key]


def graph_to_json(G, env):
    """Nodes in the env's index order + de-duplicated adjacency [neighbor, min length, min cost]."""
    adj = []
    for node in env.nodes:
        row = []
        for nb in G.successors(node):
            if nb == node:
                continue
            edges = G[node][nb].values()
            best = min(edges, key=lambda e: e.get('cost', 1.0))  # same edge the env measures
            # [neighbor, min length, min cost, time (s), road level, speed (km/h)]
            row.append([env.node_to_idx[nb],
                        min(e.get('length', 100.0) for e in edges),
                        min(e.get('cost', 1.0) for e in edges),
                        round(best.get('time', 0.0), 3),
                        ROAD_LEVEL.get(best.get('highway_type'), 0.2),
                        best.get('speed', 40.0)])
        adj.append(row)
    return {
        'nodes': [[env.node_positions[n][0], env.node_positions[n][1]] for n in env.nodes],
        'ids': [int(n) for n in env.nodes],  # OSM ids, to compare with Python results
        'adj': adj,
        'max_dist': env.max_dist,
        'max_steps': env.max_steps,
    }


# ----------------------------------------------------------------------------- runs & models

def _resolve(path):
    """Configs may hold absolute paths, or paths relative to the root or to src/."""
    for cand in (path, project_path(path), os.path.join(project_path('src'), path)):
        if os.path.exists(cand):
            return os.path.abspath(cand)
    return None


def list_runs():
    runs = []
    for cfg_path in sorted(glob.glob(project_path('results', '*', 'train_config.json'))):
        name = os.path.basename(os.path.dirname(cfg_path))
        with open(cfg_path) as f:
            cfg = json.load(f)
        # Configs store absolute paths from the machine that trained them: fall back to
        # models/<run>/ inside this project (e.g. in a fresh clone)
        model_dir = _resolve(cfg.get('model_dir', ''))
        if not model_dir and os.path.isdir(project_path('models', name)):
            model_dir = project_path('models', name)
        models = []
        if model_dir:
            ckpts = sorted(glob.glob(os.path.join(model_dir, 'checkpoint_ep*.pth')),
                           key=lambda p: int(p.rsplit('ep', 1)[1].split('.')[0]))
            models = [os.path.basename(p)[:-4] for p in ckpts]
            if os.path.exists(os.path.join(model_dir, 'final_model.pth')):
                models.append('final_model')
        if not models:
            continue
        summary = None
        summary_path = os.path.join(os.path.dirname(cfg_path), 'evaluation_results_summary.json')
        if os.path.exists(summary_path):
            with open(summary_path) as f:
                summary = json.load(f)
        runs.append({'run': name, 'nodes': cfg['small_graph_nodes'], 'episodes': cfg['episodes'],
                     'size': cfg.get('size'), 'n_pairs': cfg.get('n_pairs'), 'summary': summary,
                     'created': os.path.getmtime(cfg_path),
                     'max_steps': cfg['max_steps'], 'models': ['untrained'] + models,
                     'features': cfg.get('features', []), 'no_uturn': cfg.get('no_uturn', False),
                     'objective': cfg.get('objective'),
                     'city': cfg.get('city') or 'tunis',
                     'area_label': (CITIES.get(cfg.get('city') or 'tunis') or {}).get('label', cfg.get('city')),
                     'cfg': cfg, 'model_dir': model_dir})
    return runs


def find_run(name):
    return next((r for r in list_runs() if r['run'] == name), None)


def network_to_json(q_network, features, no_uturn=False, objective=None):
    layers = [m for m in q_network.network if isinstance(m, torch.nn.Linear)]
    return {'features': list(features), 'no_uturn': bool(no_uturn), 'objective': objective,
            'layers': [{'w': l.weight.detach().cpu().tolist(), 'b': l.bias.detach().cpu().tolist()}
                       for l in layers]}


def load_model_json(run, name):
    if name == 'untrained':
        torch.manual_seed(0)
        features = run['cfg'].get('features', [])
        agent = DQNAgent(n_nodes=1, state_dim=RoutingEnv.feature_dim(features),
                         hidden_dim=run['cfg'].get('hidden_dim', 128), device='cpu')
        return network_to_json(agent.q_network, features, run['cfg'].get('no_uturn', False),
                               run['cfg'].get('objective'))
    ckpt = torch.load(os.path.join(run['model_dir'], name + '.pth'), map_location='cpu')
    if ckpt.get('model_type') != 'per_action_features':
        raise ValueError('old model format')
    agent = DQNAgent(n_nodes=1, state_dim=ckpt['state_dim'], hidden_dim=ckpt.get('hidden_dim', 128),
                     device='cpu')
    agent.q_network.load_state_dict(ckpt['q_network_state_dict'])
    return network_to_json(agent.q_network, ckpt.get('features', []), ckpt.get('no_uturn', False),
                           ckpt.get('objective'))


def test_pairs_idx(run, env):
    path = os.path.join(project_path('results', run['run']), 'train_test_splits.json')
    with open(path) as f:
        pairs = json.load(f)['test_pairs']
    return [[env.node_to_idx[s], env.node_to_idx[g]] for s, g in pairs
            if s in env.node_to_idx and g in env.node_to_idx]


def run_results(run):
    """Evaluation summary + success by trip length, for the results tab."""
    import pandas as pd
    out = {'run': run['run'], 'cfg': {k: run['cfg'].get(k) for k in (
        'size', 'small_graph_nodes', 'episodes', 'n_pairs', 'max_steps', 'features', 'no_uturn', 'seed', 'objective')},
        'summary': None, 'bins': [], 'training': None}
    log_dir = project_path('results', run['run'])
    csv = os.path.join(log_dir, 'evaluation_results.csv')
    if os.path.exists(csv):
        df = pd.read_csv(csv)
        with open(os.path.join(log_dir, 'evaluation_results_summary.json')) as f:
            out['summary'] = json.load(f)
        top = max(1.0, float(df['dijkstra_distance_km'].max()))
        edges = [0, top / 4, top / 2, 3 * top / 4, top + 1e-9]
        for lo, hi in zip(edges[:-1], edges[1:]):
            sub = df[(df['dijkstra_distance_km'] > lo) & (df['dijkstra_distance_km'] <= hi)]
            if len(sub):
                out['bins'].append({'lo_km': round(lo, 1), 'hi_km': round(hi, 1), 'n': int(len(sub)),
                                    'success': float(sub['rl_success'].mean())})
    metrics = os.path.join(log_dir, 'training_metrics.json')
    if os.path.exists(metrics):
        with open(metrics) as f:
            m = json.load(f)
        succ = m.get('episode_success', [])
        out['training'] = {'episodes': len(succ),
                           'final_success': float(np.mean(succ[-100:])) if succ else None}
    return out


def list_areas():
    out = []
    for area_id, a in CITIES.items():
        out.append({'id': area_id, 'label': a['label'], 'kind': a['kind'], 'place': a.get('place'),
                    'nodes': a.get('nodes'), 'bbox': a.get('bbox'), 'center': a.get('center'),
                    'radius_m': a.get('radius_m'), 'km2': a.get('km2'), 'builtin': bool(a.get('builtin'))})
    return out


AREA_JOB = {'thread': None}
_preview_cache = {}


def area_preview(area_id):
    """The area's road network as segments [lat1, lon1, lat2, lon2, class] + stats, for the map."""
    if area_id not in _preview_cache:
        G = load_city_graph(area_id)
        segs, seen = [], set()
        classes = {'main': 0, 'secondary': 1, 'local': 2}
        for u, v, d in G.edges(data=True):
            pair = (min(u, v), max(u, v))
            if pair in seen:
                continue
            seen.add(pair)
            a, b = G.nodes[u], G.nodes[v]
            segs.append([round(a['y'], 5), round(a['x'], 5), round(b['y'], 5), round(b['x'], 5),
                         classes[road_class(d.get('highway'))]])
        stats = CITIES[area_id].get('stats') or network_stats(G)
        _preview_cache[area_id] = {'segments': segs, 'stats': stats}
    return _preview_cache[area_id]


def add_area_async(body):
    t = AREA_JOB['thread']
    if t and t.is_alive():
        raise RuntimeError('un téléchargement de zone est déjà en cours')
    label = (body.get('label') or '').strip() or None
    kind = body.get('kind')
    what = body.get('name') if kind == 'place' else 'zone sur la carte'

    def job():
        TRAINER.emit({'type': 'area_status', 'state': 'downloading', 'label': what})
        try:
            def progress(stage, text):
                TRAINER.emit({'type': 'area_status', 'state': 'progress', 'stage': stage, 'text': text,
                              'label': what})
            area = add_area(kind, name=body.get('name'), lat=body.get('lat'), lon=body.get('lon'),
                            radius_m=body.get('radius_m', 3000), label=label, progress=progress)
            TRAINER.emit({'type': 'area_status', 'state': 'ready', 'area': area})
        except Exception as e:
            TRAINER.emit({'type': 'area_status', 'state': 'error', 'label': what, 'message': str(e)})

    AREA_JOB['thread'] = threading.Thread(target=job, daemon=True)
    AREA_JOB['thread'].start()


def remove_area(area_id):
    used = [r['run'] for r in list_runs() if (r['cfg'].get('city') or 'tunis') == area_id]
    if used:
        raise RuntimeError(f'zone utilisée par les runs : {", ".join(used)}. Supprimez-les d\'abord (onglet C).')
    delete_area(area_id)


def delete_run(name):
    if TRAINER.cfg and TRAINER.cfg.get('run_name') == name and TRAINER.status in ('loading', 'running', 'paused', 'evaluating'):
        raise RuntimeError('ce run est en cours, arrêtez-le avant de le supprimer')
    log_dir, model_dir = run_dirs(name)
    if not os.path.isdir(log_dir) and not os.path.isdir(model_dir):
        raise ValueError('run introuvable')
    for d in (log_dir, model_dir):
        if os.path.isdir(d):
            shutil.rmtree(d)


# ----------------------------------------------------------------------------- live training

class LiveTrainer:
    """Runs DQN training in a background thread and broadcasts what happens."""

    def __init__(self):
        self.clients = []
        self.clients_lock = threading.Lock()
        self.thread = None
        self.status = 'idle'  # idle | loading | running | paused | evaluating | done
        self.eval_thread = None
        self.cfg = None
        self.history = []  # per-episode summaries, replayed to new clients
        self.resume_event = threading.Event()
        self.resume_event.set()
        self.stop_flag = False
        self.step_delay = 0.0  # seconds per step; 0 = fast mode
        self.trace_interval = 4.0  # fast mode: show one full episode every N seconds
        self.agent = None
        self.graph_cfg = None

    # --- broadcasting
    def subscribe(self):
        q = queue.Queue(maxsize=20000)
        with self.clients_lock:
            self.clients.append(q)
        return q

    def unsubscribe(self, q):
        with self.clients_lock:
            if q in self.clients:
                self.clients.remove(q)

    def emit(self, event):
        data = json.dumps(event)
        with self.clients_lock:
            for q in self.clients:
                try:
                    q.put_nowait(data)
                except queue.Full:
                    pass

    def snapshot(self):
        return {'type': 'hello', 'status': self.status, 'cfg': self.cfg, 'history': self.history,
                'step_delay_ms': int(self.step_delay * 1000), 'trace_interval_s': self.trace_interval}

    def set_status(self, status):
        self.status = status
        self.emit({'type': 'status', 'status': status})

    # --- control
    def start(self, map_name='tunis:small', episodes=1500, n_pairs=200, seed=42, features=None,
              no_uturn=True, run_name=None, objective='distance'):
        if self.thread and self.thread.is_alive():
            raise RuntimeError('un entraînement est déjà en cours')
        log_dir, model_dir = run_dirs(run_name)
        if os.path.exists(log_dir) or os.path.exists(model_dir):
            raise ValueError(f'le run « {run_name} » existe déjà : choisissez un autre nom ou supprimez-le')
        city, _, size = map_name.partition(':')
        if city not in CITIES or size not in MAP_SIZES:
            raise ValueError(f'unknown map {map_name}')
        self.cfg = dict(MAP_SIZES[size], map=map_name, city=city, size=size, no_uturn=bool(no_uturn),
                        run_name=run_name, objective=objective,
                        episodes=int(episodes), n_pairs=int(n_pairs), seed=int(seed),
                        distance_weight=0.0 if objective == 'time' else 1.0,
                        time_weight=1.0 if objective == 'time' else 0.0, quality_weight=0.0, hidden_dim=128,
                        learning_rate=0.0005, gamma=0.99, epsilon_start=1.0, epsilon_end=0.01,
                        buffer_capacity=50000, batch_size=64, target_update_freq=10,
                        use_small_graph=True, test_ratio=0.2,
                        features=RoutingEnv.normalize_features(features),
                        model_dir=model_dir,
                        log_dir=log_dir,
                        graph_cache=city_cache_path(city))
        self.cfg['epsilon_decay'] = (self.cfg['epsilon_end'] / self.cfg['epsilon_start']) ** (
            1.0 / (0.6 * self.cfg['episodes']))
        self.history = []
        self.stop_flag = False
        self.resume_event.set()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def pause(self):
        if self.status == 'running':
            self.resume_event.clear()
            self.set_status('paused')

    def resume(self):
        if self.status == 'paused':
            self.resume_event.set()
            self.set_status('running')

    def stop(self):
        self.stop_flag = True
        self.resume_event.set()

    # --- training loop (mirrors train.py)
    def _run(self):
        try:
            self._train()
        except Exception as e:  # report to the page instead of dying silently
            self.emit({'type': 'error', 'message': f'{e.__class__.__name__}: {e}'})
            self.set_status('idle')

    def _train(self):
        cfg = self.cfg
        self.set_status('loading')
        G, _, _ = get_graph(cfg)
        env = RoutingEnv(G, max_steps=cfg['max_steps'], features=cfg['features'], no_uturn=cfg['no_uturn'],
                         objective=cfg['objective'])
        # Keep A->B distances inside the area: at most 70 % of its diagonal
        diag = env.max_dist
        cfg['max_distance'] = round(min(cfg['max_distance'], 0.7 * diag))
        cfg['min_distance'] = round(min(cfg['min_distance'], 0.15 * diag))
        self.graph_cfg = cfg
        random.seed(cfg['seed'])
        np.random.seed(cfg['seed'])
        torch.manual_seed(cfg['seed'])

        pairs = get_random_node_pairs(G, n_pairs=cfg['n_pairs'], min_distance=cfg['min_distance'],
                                      max_distance=cfg['max_distance'], seed=cfg['seed'])
        train_pairs, test_pairs = split_train_test(pairs, test_ratio=cfg['test_ratio'], seed=cfg['seed'])

        # Save config/splits now so the run shows up in the other tabs
        os.makedirs(cfg['log_dir'], exist_ok=True)
        os.makedirs(cfg['model_dir'], exist_ok=True)
        with open(os.path.join(cfg['log_dir'], 'train_config.json'), 'w') as f:
            json.dump(cfg, f, indent=2)
        with open(os.path.join(cfg['log_dir'], 'train_test_splits.json'), 'w') as f:
            json.dump({'train_pairs': [[int(s), int(g)] for s, g in train_pairs],
                       'test_pairs': [[int(s), int(g)] for s, g in test_pairs]}, f)

        agent = DQNAgent(n_nodes=len(G), state_dim=env.n_features, features=env.features, no_uturn=env.no_uturn,
                         objective=env.objective,
                         hidden_dim=cfg['hidden_dim'],
                         learning_rate=cfg['learning_rate'], gamma=cfg['gamma'],
                         epsilon_start=cfg['epsilon_start'], epsilon_end=cfg['epsilon_end'],
                         epsilon_decay=cfg['epsilon_decay'], buffer_capacity=cfg['buffer_capacity'],
                         batch_size=cfg['batch_size'], target_update_freq=cfg['target_update_freq'],
                         device='cpu')
        self.agent = agent
        self.emit({'type': 'started', 'cfg': cfg})
        self.set_status('running')

        last_trace = 0.0
        ckpt_every = max(50, cfg['episodes'] // 10)
        for ep in range(cfg['episodes']):
            if self.stop_flag:
                break
            start, goal = train_pairs[ep % len(train_pairs)]
            live = self.step_delay > 0
            traced = live or (time.time() - last_trace >= self.trace_interval)
            if traced:
                last_trace = time.time()
                self.emit({'type': 'ep_start', 'ep': ep + 1, 'start': env.node_to_idx[start],
                           'goal': env.node_to_idx[goal], 'epsilon': agent.epsilon, 'live': live})

            summary, steps = self._episode(env, agent, start, goal, cfg['max_steps'], traced, live)
            summary.update(ep=ep + 1, epsilon=agent.epsilon)

            if (ep + 1) % cfg['target_update_freq'] == 0:
                agent.update_target_network()
            agent.decay_epsilon()

            self.history.append(summary)
            self.emit(dict(summary, type='episode'))
            if traced and not live:
                self.emit({'type': 'trace', 'ep': ep + 1, 'start': env.node_to_idx[start],
                           'goal': env.node_to_idx[goal], 'steps': steps, 'success': summary['success']})
            elif traced:
                self.emit({'type': 'ep_end', 'ep': ep + 1, 'success': summary['success']})
            if (ep + 1) % ckpt_every == 0:
                agent.save_model(os.path.join(cfg['model_dir'], f'checkpoint_ep{ep + 1}.pth'))

        agent.save_model(os.path.join(cfg['model_dir'], 'final_model.pth'))
        with open(os.path.join(cfg['log_dir'], 'training_metrics.json'), 'w') as f:
            json.dump({k: [h[k] for h in self.history] for k in ('success', 'reward', 'steps', 'loss', 'epsilon')}
                      | {'episode_success': [h['success'] for h in self.history]}, f)

        # Evaluate on the held-out test trips right away, so results are ready in tab C
        self.set_status('evaluating')
        self._evaluate(cfg['run_name'], G)
        self.set_status('done')

    def evaluate_async(self, name):
        if self.eval_thread and self.eval_thread.is_alive():
            raise RuntimeError('une évaluation est déjà en cours')
        if self.status in ('loading', 'evaluating') or (
                self.cfg and self.cfg.get('run_name') == name and self.status in ('running', 'paused')):
            raise RuntimeError('ce run est en cours d\'entraînement')
        run_dirs(name)
        self.eval_thread = threading.Thread(target=self._evaluate_safe, args=(name,), daemon=True)
        self.eval_thread.start()

    def _evaluate_safe(self, name):
        try:
            self._evaluate(name)
        except Exception as e:
            self.emit({'type': 'eval_error', 'run': name, 'message': f'{e.__class__.__name__}: {e}'})

    def _evaluate(self, name, G=None):
        log_dir, model_dir = run_dirs(name)
        args = evaluate_mod.args_for_run(log_dir, os.path.join(model_dir, 'final_model.pth'),
                                         os.path.join(log_dir, 'evaluation_results.csv'))
        if G is None:
            with open(os.path.join(log_dir, 'train_config.json')) as f:
                G = get_graph(json.load(f))[0]
        self.emit({'type': 'eval_progress', 'run': name, 'done': 0, 'total': 0})

        def progress(i, n):
            if i % 5 == 0:
                self.emit({'type': 'eval_progress', 'run': name, 'done': i, 'total': n})
        _, summary = evaluate_mod.evaluate(args, progress=progress, G=G)
        self.emit({'type': 'eval_done', 'run': name, 'summary': summary})

    def _episode(self, env, agent, start, goal, max_steps, traced, live):
        state = env.reset(start, goal)
        total, losses, steps = 0.0, [], []
        for _ in range(max_steps):
            self.resume_event.wait()
            if self.stop_flag:
                break
            actions = state['actions']
            with torch.no_grad():
                q = agent.q_network(torch.as_tensor(state['action_features'])).tolist()
            if not isinstance(q, list):
                q = [q]
            explore = random.random() < agent.epsilon
            action = random.choice(actions) if explore else actions[int(np.argmax(q))]
            next_state, reward, done, _ = env.step(action)
            agent.store_experience(state, action, reward, next_state, done)
            loss = agent.train_step()
            if loss > 0:
                losses.append(loss)
            total += reward
            if traced:
                step = {'n': env.node_to_idx[state['current_node']],
                        'c': [[a, round(v, 3)] for a, v in zip(actions, q)],
                        'a': action, 'x': int(explore), 'r': round(reward, 2)}
                if live:
                    self.emit(dict(step, type='step'))
                    time.sleep(self.step_delay)
                else:
                    steps.append(step)
            state = next_state
            if done:
                break
        success = env.current_node == env.goal_node
        return {'success': int(success), 'reward': round(total, 1), 'steps': env.steps,
                'loss': round(float(np.mean(losses)), 4) if losses else 0.0}, steps


TRAINER = LiveTrainer()


# ----------------------------------------------------------------------------- HTTP

CONTENT_TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'application/javascript; charset=utf-8',
                 '.css': 'text/css; charset=utf-8', '.json': 'application/json'}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):  # keep the console quiet
        pass

    def handle(self):
        # A page reload can cut a request mid-response: harmless, so no traceback
        try:
            super().handle()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass

    def _send(self, code, body, ctype='application/json'):
        data = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header('Content-Type', ctype)
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        url = urlparse(self.path)
        qs = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path == '/api/runs':
                keys = ('run', 'nodes', 'episodes', 'max_steps', 'models', 'features', 'no_uturn', 'objective', 'city', 'area_label',
                        'size', 'n_pairs', 'summary', 'created')
                return self._send(200, [{k: r[k] for k in keys} for r in list_runs()])
            if url.path == '/api/areas':
                return self._send(200, list_areas())
            if url.path == '/api/area_preview':
                if qs.get('id') not in CITIES:
                    return self._send(404, {'error': 'zone introuvable'})
                return self._send(200, area_preview(qs['id']))
            if url.path == '/api/results':
                run = find_run(qs['run'])
                if run is None:
                    return self._send(404, {'error': 'run introuvable'})
                return self._send(200, run_results(run))
            if url.path == '/api/graph':
                run = find_run(qs['run'])
                if run is None:
                    return self._send(404, {'error': 'unknown run'})
                _, env, gj = get_graph(run['cfg'])
                return self._send(200, dict(gj, test_pairs=test_pairs_idx(run, env)))
            if url.path == '/api/live_graph':
                if TRAINER.graph_cfg is None:
                    return self._send(404, {'error': 'no live run'})
                return self._send(200, get_graph(TRAINER.graph_cfg)[2])
            if url.path == '/api/model':
                run = find_run(qs['run'])
                return self._send(200, load_model_json(run, qs['name']))
            if url.path == '/api/train/stream':
                return self._stream()
            return self._static(url.path)
        except Exception as e:
            return self._send(500, {'error': f'{e.__class__.__name__}: {e}'})

    def do_POST(self):
        url = urlparse(self.path)
        length = int(self.headers.get('Content-Length', 0))
        body = json.loads(self.rfile.read(length) or b'{}')
        try:
            if url.path == '/api/train/start':
                TRAINER.start(body.get('map', 'tunis:small'), body.get('episodes', 1500), body.get('n_pairs', 200),
                              features=body.get('features', []), no_uturn=body.get('no_uturn', True),
                              run_name=body.get('run_name'), objective=body.get('objective', 'distance'))
                return self._send(200, {'ok': True})
            if url.path == '/api/runs/evaluate':
                TRAINER.evaluate_async(body.get('run'))
                return self._send(200, {'ok': True})
            if url.path == '/api/areas/add':
                add_area_async(body)
                return self._send(200, {'ok': True})
            if url.path == '/api/areas/delete':
                remove_area(body.get('id'))
                return self._send(200, {'ok': True})
            if url.path == '/api/runs/delete':
                delete_run(body.get('run'))
                return self._send(200, {'ok': True})
            if url.path == '/api/train/control':
                action = body.get('action')
                if action == 'pause':
                    TRAINER.pause()
                elif action == 'resume':
                    TRAINER.resume()
                elif action == 'stop':
                    TRAINER.stop()
                if 'step_delay_ms' in body:
                    TRAINER.step_delay = max(0.0, float(body['step_delay_ms']) / 1000.0)
                if 'trace_interval_s' in body:
                    TRAINER.trace_interval = max(0.5, float(body['trace_interval_s']))
                return self._send(200, {'ok': True})
            return self._send(404, {'error': 'not found'})
        except Exception as e:
            return self._send(400, {'error': f'{e.__class__.__name__}: {e}'})

    def _stream(self):
        self.send_response(200)
        self.send_header('Content-Type', 'text/event-stream')
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        q = TRAINER.subscribe()
        try:
            self.wfile.write(f'data: {json.dumps(TRAINER.snapshot())}\n\n'.encode())
            self.wfile.flush()
            while True:
                try:
                    data = q.get(timeout=15)
                    self.wfile.write(f'data: {data}\n\n'.encode())
                except queue.Empty:
                    self.wfile.write(b': keep-alive\n\n')
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        finally:
            TRAINER.unsubscribe(q)

    def _static(self, path):
        rel = 'index.html' if path in ('', '/') else path.lstrip('/')
        full = os.path.abspath(os.path.join(WEB_DIR, rel))
        if not full.startswith(WEB_DIR) or not os.path.isfile(full):
            return self._send(404, {'error': 'not found'})
        with open(full, 'rb') as f:
            return self._send(200, f.read(), CONTENT_TYPES.get(os.path.splitext(full)[1], 'application/octet-stream'))


def main():
    parser = argparse.ArgumentParser(description='Live visualization server for the DQN routing agent')
    parser.add_argument('--port', type=int, default=8000)
    args = parser.parse_args()
    server = ThreadingHTTPServer(('127.0.0.1', args.port), Handler)
    server.daemon_threads = True
    print(f'Open http://localhost:{args.port}  (Ctrl+C to stop)')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
