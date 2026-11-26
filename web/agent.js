// In-browser copy of src/env_routing.py (features, reward) and the Q-network forward pass.
// Must stay in sync with the Python code; tools/check_js_agent.js verifies they agree.
(function (root) {
  'use strict';

  const R = 6371000;
  const toRad = (d) => (d * Math.PI) / 180;

  // Same formula as env_routing.haversine_distance
  function haversine(lat1, lon1, lat2, lon2) {
    const dlat = toRad(lat2) - toRad(lat1);
    const dlon = toRad(lon2) - toRad(lon1);
    const a = Math.sin(dlat / 2) ** 2 + Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dlon / 2) ** 2;
    return 2 * Math.asin(Math.sqrt(a)) * R;
  }

  // Q-network: Linear -> ReLU -> Linear -> ReLU -> Linear(1)
  class QNet {
    constructor(json) {
      this.layers = json.layers;
    }
    q(x) {
      let h = x;
      this.layers.forEach((layer, li) => {
        const out = new Array(layer.b.length);
        for (let i = 0; i < layer.b.length; i++) {
          let s = layer.b[i];
          const w = layer.w[i];
          for (let j = 0; j < h.length; j++) s += w[j] * h[j];
          out[i] = li < this.layers.length - 1 ? Math.max(0, s) : s;
        }
        h = out;
      });
      return h[0];
    }
  }

  // Optional feature groups, same names/order as RoutingEnv.OPTIONAL_FEATURES in Python
  const OPTIONAL_FEATURES = ['direction', 'lookahead', 'visits', 'roadtype'];
  const REF_SPEED_MS = 50 / 3.6;  // same as env_routing.REF_SPEED_MS

  class RoutingEnv {
    constructor(graph, features, noUturn, objective) {
      this.g = graph; // {nodes: [[lat, lon]], adj: [[[nb, len, cost, time, level, speed]]], max_dist, max_steps}
      this.objective = objective || null;  // null = original reward
      this.features = OPTIONAL_FEATURES.filter((f) => (features || []).includes(f));
      this.noUturn = !!noUturn;
    }
    dist(a, b) {
      const p = this.g.nodes[a], q = this.g.nodes[b];
      return haversine(p[0], p[1], q[0], q[1]);
    }
    reset(start, goal) {
      this.start = start;
      this.goal = goal;
      this.cur = start;
      this.steps = 0;
      this.visited = new Set([start]);
      this.visits = new Map([[start, 1]]);
      this.path = [start];
      this.done = false;
      this.totalReward = 0;
      return this.candidates();
    }
    // Candidate moves with the same 8 features as RoutingEnv.get_action_features
    candidates() {
      const curDist = this.dist(this.cur, this.goal);
      let moves = this.g.adj[this.cur];
      if (this.noUturn && this.path.length >= 2) {  // same rule as RoutingEnv.get_available_actions
        const cameFrom = this.path[this.path.length - 2];
        const forward = moves.filter(([nb]) => nb !== cameFrom);
        if (forward.length) moves = forward;
      }
      return moves.map(([nb, len, cost, time, level, speed]) => {
        const dNext = this.dist(nb, this.goal);
        const edgeLen = Math.max(1.0, len);
        return {
          node: nb, length: len, cost, time, level, speed,
          costM: this.objective === 'time' ? time * REF_SPEED_MS : len,
          progress: curDist - dNext,
          features: [
            (curDist - dNext) / edgeLen,
            dNext / this.g.max_dist,
            curDist / this.g.max_dist,
            Math.min(edgeLen / 500.0, 2.0),
            cost,
            this.visited.has(nb) ? 1 : 0,
            nb === this.goal ? 1 : 0,
            this.steps / this.g.max_steps,
          ].concat(this.extra(nb, dNext, level, speed)),
        };
      });
    }
    // Same as RoutingEnv._extra_features
    extra(nb, dNext, level, speed) {
      const out = [];
      const cur = this.cur;
      if (this.features.includes('direction')) {
        const [lat0, lon0] = this.g.nodes[cur], [lat1, lon1] = this.g.nodes[nb], [latg, long] = this.g.nodes[this.goal];
        const k = Math.cos(toRad(lat0));
        const rx = (lon1 - lon0) * k, ry = lat1 - lat0, gx = (long - lon0) * k, gy = latg - lat0;
        const norm = Math.sqrt(rx * rx + ry * ry) * Math.sqrt(gx * gx + gy * gy);
        out.push(norm > 0 ? (rx * gx + ry * gy) / norm : 0, norm > 0 ? (gx * ry - gy * rx) / norm : 0);
      }
      if (this.features.includes('lookahead')) {
        const nexts = this.g.adj[nb].filter(([s]) => s !== nb && s !== cur);
        let best = -1;
        if (nexts.length) best = Math.max(...nexts.map(([s, len]) => (dNext - this.dist(s, this.goal)) / Math.max(1.0, len)));
        out.push(nexts.length ? 0 : 1, Math.min(nexts.length, 5) / 5, best);
      }
      if (this.features.includes('visits')) out.push(Math.min(this.visits.get(nb) || 0, 5) / 5);
      if (this.features.includes('roadtype')) out.push(level, Math.min(speed, 130) / 100);
      return out;
    }
    // Same reward as RoutingEnv.step / _calculate_reward
    step(cand) {
      this.steps += 1;
      const prev = this.dist(this.cur, this.goal);
      this.cur = cand.node;
      this.path.push(cand.node);
      const now = this.dist(this.cur, this.goal);
      // Same as RoutingEnv._calculate_reward (shaped reward when an objective is set)
      let r = this.objective ? 0.1 * ((prev - now) - cand.costM) - 0.1 : (prev - now) * 0.1 - cand.cost - 0.1;
      if (this.visited.has(cand.node) && cand.node !== this.goal) r -= Math.min(this.visits.get(cand.node) || 1, 5);
      if (cand.node === this.goal) r += 100.0;
      this.done = cand.node === this.goal;
      if (this.steps >= this.g.max_steps) { this.done = true; r -= 10.0; }
      this.visited.add(cand.node);
      this.visits.set(cand.node, (this.visits.get(cand.node) || 0) + 1);
      this.totalReward += r;
      return r;
    }
    get success() { return this.cur === this.goal; }
  }

  // Greedy decision: score every candidate road, pick the highest Q
  function decide(net, cands) {
    let best = 0;
    cands.forEach((c, i) => {
      c.q = net.q(c.features);
      if (c.q > cands[best].q) best = i;
    });
    return best;
  }

  // Dijkstra on 'cost' (the optimal route the agent is compared with)
  function dijkstra(graph, s, t) {
    const n = graph.nodes.length;
    const dist = new Float64Array(n).fill(Infinity);
    const prev = new Int32Array(n).fill(-1);
    const heap = [[0, s]];
    dist[s] = 0;
    const push = (item) => {
      heap.push(item);
      let i = heap.length - 1;
      while (i > 0) {
        const p = (i - 1) >> 1;
        if (heap[p][0] <= heap[i][0]) break;
        [heap[p], heap[i]] = [heap[i], heap[p]];
        i = p;
      }
    };
    const pop = () => {
      const top = heap[0], last = heap.pop();
      if (heap.length) {
        heap[0] = last;
        let i = 0;
        for (;;) {
          const l = 2 * i + 1, r = l + 1;
          let m = i;
          if (l < heap.length && heap[l][0] < heap[m][0]) m = l;
          if (r < heap.length && heap[r][0] < heap[m][0]) m = r;
          if (m === i) break;
          [heap[m], heap[i]] = [heap[i], heap[m]];
          i = m;
        }
      }
      return top;
    };
    while (heap.length) {
      const [d, u] = pop();
      if (u === t) break;
      if (d > dist[u]) continue;
      for (const [v, , cost] of graph.adj[u]) {
        const nd = d + cost;
        if (nd < dist[v]) { dist[v] = nd; prev[v] = u; push([nd, v]); }
      }
    }
    if (!isFinite(dist[t])) return null;
    const path = [];
    for (let v = t; v !== -1; v = prev[v]) path.push(v);
    return path.reverse();
  }

  function pathTime(graph, path) {
    let total = 0;
    for (let i = 0; i + 1 < path.length; i++) {
      const e = graph.adj[path[i]].find((x) => x[0] === path[i + 1]);
      if (e) total += e[3] || 0;
    }
    return total;
  }

  function pathLength(graph, path) {
    let total = 0;
    for (let i = 0; i + 1 < path.length; i++) {
      const e = graph.adj[path[i]].find((x) => x[0] === path[i + 1]);
      if (e) total += e[1];
    }
    return total;
  }

  const api = { haversine, QNet, RoutingEnv, decide, dijkstra, pathLength, pathTime, OPTIONAL_FEATURES, REF_SPEED_MS };
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
  else root.RoutingAgent = api;
})(this);
