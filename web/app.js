/* SmartRouting-TN live visualization: A = drive live, B = learn live. */
(() => {
  'use strict';
  const { QNet, RoutingEnv, decide, dijkstra, pathLength, pathTime } = window.RoutingAgent;
  const $ = (id) => document.getElementById(id);
  const css = getComputedStyle(document.documentElement);
  const C1 = css.getPropertyValue('--series-1').trim();   // learned decision
  const C2 = css.getPropertyValue('--series-2').trim();   // exploration
  const INK = '#0b0b0b';
  const NET_COLOR = '#7fa7d9';  // roads the current model knows
  const km = (m) => (m / 1000).toFixed(2) + ' km';
  const getJSON = async (url) => {
    const r = await fetch(url);
    const j = await r.json();
    if (!r.ok) throw new Error(j.error || r.statusText);
    return j;
  };
  const FEAT_LABEL = { direction: 'direction vers B', lookahead: 'aperçu au-delà', visits: 'nombre de passages', roadtype: 'type de route' };
  const OBJ_LABEL = { distance: 'le plus court', time: 'le plus rapide' };
  const mins = (s) => (s / 60).toFixed(1).replace('.', ',') + ' min';
  const featText = (fs) => (fs && fs.length ? 'base + ' + fs.map((f) => FEAT_LABEL[f]).join(' + ') : 'caractéristiques de base seulement');
  const post = (url, body) => fetch(url, { method: 'POST', body: JSON.stringify(body || {}) }).then((r) => r.json());

  // ------------------------------------------------------------------ map
  const map = L.map('map', { preferCanvas: true, zoomControl: true }).setView([36.80, 10.18], 13);
  L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {
    maxZoom: 19, className: 'osm-tiles',
    attribution: '&copy; OpenStreetMap contributors',
  }).addTo(map);
  const renderer = L.canvas({ padding: 0.3 });
  const ll = (g, i) => g.nodes[i];

  const networkLayers = new Map(); // graph key -> layer (road network the agent knows)
  function showNetwork(key, g) {
    networkLayers.forEach((layer) => map.removeLayer(layer));
    if (!g) return;
    if (!networkLayers.has(key)) {
      const segs = [];
      g.adj.forEach((row, u) => row.forEach(([v]) => { if (u < v || !g.adj[v].some((e) => e[0] === u)) segs.push([g.nodes[u], g.nodes[v]]); }));
      networkLayers.set(key, L.polyline(segs, { renderer, color: NET_COLOR, weight: 1.6, opacity: 0.75, interactive: false }));
    }
    networkLayers.get(key).addTo(map);
  }
  function fitGraph(g) {
    const lats = g.nodes.map((p) => p[0]), lons = g.nodes.map((p) => p[1]);
    map.fitBounds([[Math.min(...lats), Math.min(...lons)], [Math.max(...lats), Math.max(...lons)]], { padding: [20, 20] });
  }
  const pin = (latlng, letter) => L.marker(latlng, {
    icon: L.divIcon({ className: '', html: `<div class="pin ${letter.toLowerCase()}">${letter}</div>`, iconSize: [26, 26], iconAnchor: [13, 13] }),
    interactive: false, zIndexOffset: 1000,
  });

  // Draw the candidate roads at the current intersection, labelled with their Q-value
  function drawCandidates(layer, g, cur, cands, bestIdx, chosenIdx, explored) {
    layer.clearLayers();
    cands.forEach((c, i) => {
      const isBest = i === bestIdx;
      const isChosen = i === chosenIdx;
      const color = isChosen ? (explored ? C2 : C1) : (isBest ? C1 : '#5d5c58');
      L.polyline([ll(g, cur), ll(g, c.node)], {
        renderer, color, weight: isChosen || isBest ? 6 : 3, opacity: isChosen || isBest ? 0.95 : 0.7,
        dashArray: isBest && !isChosen ? '6 6' : null, interactive: false,
      }).addTo(layer);
      if (c.q !== undefined) {
        const mid = [(ll(g, cur)[0] * 0.35 + ll(g, c.node)[0] * 0.65), (ll(g, cur)[1] * 0.35 + ll(g, c.node)[1] * 0.65)];
        L.tooltip({ permanent: true, direction: 'center', className: 'qlabel' + (isBest ? ' best' : '') })
          .setLatLng(mid).setContent(c.q.toFixed(1)).addTo(layer);
      }
    });
    L.circleMarker(ll(g, cur), { renderer, radius: 7, color: '#fff', weight: 2, fillColor: INK, fillOpacity: 1, interactive: false }).addTo(layer);
  }
  function keepInView(latlng) {
    if (!map.getBounds().pad(-0.15).contains(latlng)) map.panTo(latlng, { animate: true, duration: 0.3 });
  }

  // ------------------------------------------------------------------ tabs
  let activeTab = 'drive';
  document.querySelectorAll('.tab').forEach((btn) => btn.addEventListener('click', () => {
    activeTab = btn.dataset.tab;
    document.querySelectorAll('.tab').forEach((b) => {
      b.classList.toggle('active', b === btn);
      b.setAttribute('aria-selected', b === btn);
    });
    $('tab-drive').hidden = activeTab !== 'drive';
    $('tab-learn').hidden = activeTab !== 'learn';
    $('tab-results').hidden = activeTab !== 'results';
    Drive.hide(); Learn.hide();
    if (activeTab === 'drive') Drive.show();
    else if (activeTab === 'learn') Learn.show();
    else Results.show();
  }));
  function openTab(name) { document.querySelector(`.tab[data-tab="${name}"]`).click(); }

  // ================================================================== A. DRIVE
  const Drive = (() => {
    const SPEEDS = [1, 2, 4, 8, 16, 40, 400];
    const layers = { dij: L.layerGroup(), path: L.layerGroup(), cand: L.layerGroup(), pins: L.layerGroup() };
    let runs = [], run = null, g = null, net = null, netFeatures = [], netNoUturn = false, netObjective = null;
    let A = null, B = null, env = null, cands = null, best = -1, timer = null, dijPath = null;
    let pendingRun = null;

    function show() {
      Object.values(layers).forEach((l) => l.addTo(map));
      showNetwork('run:' + (run && run.run), g);
      const want = pendingRun;
      pendingRun = null;
      loadRuns(true, want);
    }
    function openRun(name) { pendingRun = name; }
    function hide() { stop(); Object.values(layers).forEach((l) => map.removeLayer(l)); }

    async function loadRuns(keep, want) {
      const prev = want || $('runSel').value;
      runs = await getJSON('/api/runs');
      $('runSel').innerHTML = runs.map((r) =>
        `<option value="${r.run}">${r.run} · ${r.area_label || r.city} ${r.nodes >= 100000 ? 'entière' : r.nodes + ' nœuds'}${r.features.length ? ' · +' + r.features.length + ' vue(s)' : ''}</option>`).join('');
      const pick = (keep || want) && runs.some((r) => r.run === prev) ? prev
        : (runs[0] || {}).run;
      if (!runs.length) { $('driveHint').textContent = 'Aucun modèle pour l\'instant : entraînez-en un dans l\'onglet B.'; return; }
      if (pick) $('runSel').value = pick;
      if (!keep || want || !g || (run && run.run !== pick)) await selectRun();
      else fillModels();
    }

    function fillModels() {
      run = runs.find((r) => r.run === $('runSel').value);
      const prev = $('modelSel').value;
      const label = (m) => m === 'untrained' ? 'Non entraîné (épisode 0)'
        : m === 'final_model' ? 'Final (fin d\'entraînement)' : 'Épisode ' + m.replace('checkpoint_ep', '');
      $('modelSel').innerHTML = run.models.map((m) => `<option value="${m}">${label(m)}</option>`).join('');
      $('modelSel').value = run.models.includes(prev) ? prev : run.models[run.models.length - 1];
    }
    async function selectRun() {
      stop();
      fillModels();
      $('driveHint').textContent = 'Chargement de la carte…';
      g = await getJSON('/api/graph?run=' + encodeURIComponent(run.run));
      showNetwork('run:' + run.run, g);
      fitGraph(g);
      clearTrip();
      await selectModel();
      $('driveHint').innerHTML = `Cliquez sur une route <b style="color:${NET_COLOR}">en bleu clair</b> (la zone du modèle) pour placer <b>A</b>, puis <b>B</b>.`;
    }
    async function selectModel() {
      const mj = await getJSON(`/api/model?run=${encodeURIComponent(run.run)}&name=${$('modelSel').value}`);
      net = new QNet(mj);
      netFeatures = mj.features || [];
      netNoUturn = !!mj.no_uturn;
      netObjective = mj.objective || null;
      $('modelSees').innerHTML = `Objectif : <b>${OBJ_LABEL[netObjective] || 'le plus court (ancienne récompense)'}</b> · ce cerveau voit : <b>${featText(netFeatures)}</b>${netNoUturn ? ' · demi-tour immédiat interdit' : ''}`;
      if (A !== null && B !== null) restart();
    }

    // Snap a click to the nearest road the model knows, then to that road's closest end.
    // Clicks further than MAX_SNAP_M from any known road are refused instead of jumping away.
    const MAX_SNAP_M = 150;
    let segCache = null;
    function segments() {
      if (segCache && segCache.g === g) return segCache.list;
      const list = [];
      g.adj.forEach((row, u) => row.forEach(([v]) => { if (u < v || !g.adj[v].some((e) => e[0] === u)) list.push([u, v]); }));
      segCache = { g, list };
      return list;
    }
    function snap(latlng) {
      const k = Math.cos(latlng.lat * Math.PI / 180), M = 111320;  // metres per degree
      const px = latlng.lng * k * M, py = latlng.lat * M;
      let best = { d: Infinity, node: 0 };
      for (const [u, v] of segments()) {
        const ax = g.nodes[u][1] * k * M, ay = g.nodes[u][0] * M, bx = g.nodes[v][1] * k * M, by = g.nodes[v][0] * M;
        const dx = bx - ax, dy = by - ay, len2 = dx * dx + dy * dy;
        const t = len2 ? Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / len2)) : 0;
        const d = Math.hypot(px - (ax + t * dx), py - (ay + t * dy));
        if (d < best.d) best = { d, node: t < 0.5 ? u : v };
      }
      return best;
    }
    const snapLayer = L.layerGroup().addTo(map);
    function showSnap(latlng, node, ok) {
      snapLayer.clearLayers();
      if (ok) L.polyline([latlng, ll(g, node)], { renderer, color: INK, weight: 1.5, dashArray: '3 4', interactive: false }).addTo(snapLayer);
      L.circleMarker(latlng, { renderer, radius: 4, color: ok ? INK : '#c62828', weight: 2, fillOpacity: 0, interactive: false }).addTo(snapLayer);
      setTimeout(() => snapLayer.clearLayers(), 2500);
    }
    function onClick(e) {
      if (activeTab !== 'drive' || !g) return;
      const s = snap(e.latlng);
      if (s.d > MAX_SNAP_M) {
        showSnap(e.latlng, s.node, false);
        $('driveHint').innerHTML = `Ce point est à ${Math.round(s.d)} m de la route la plus proche que ce modèle connaît. ` +
          `Cliquez sur une route <b style="color:${NET_COLOR}">en bleu clair</b> : c'est la zone sur laquelle le modèle a été entraîné.`;
        return;
      }
      if (s.d > 20) showSnap(e.latlng, s.node, true);
      if (A === null || B !== null) {
        clearTrip(); A = s.node; drawPins();
        $('driveHint').innerHTML = 'Maintenant cliquez pour placer <b>B</b> (arrivée).';
        return;
      }
      if (s.node === A) { $('driveHint').innerHTML = 'B est au même endroit que A : cliquez un peu plus loin.'; return; }
      B = s.node;
      setTrip(A, B);
    }
    function drawPins() {
      layers.pins.clearLayers();
      if (A !== null) pin(ll(g, A), 'A').addTo(layers.pins);
      if (B !== null) pin(ll(g, B), 'B').addTo(layers.pins);
    }
    function setTrip(a, b) {
      A = a; B = b;
      drawPins();
      dijPath = dijkstra(g, A, B);
      drawDij();
      $('driveHint').innerHTML = `Trajet prêt. Chemin optimal (${OBJ_LABEL[netObjective] || 'le plus court'}) : ${km(pathLength(g, dijPath))}, ${mins(pathTime(g, dijPath))}. Appuyez sur <b>▶ Lancer</b>.`;
      restart();
    }
    function drawDij() {
      layers.dij.clearLayers();
      if (dijPath && $('showDij').checked) {
        L.polyline(dijPath.map((i) => ll(g, i)), { renderer, color: INK, weight: 3, opacity: 0.55, dashArray: '2 7', interactive: false })
          .bindTooltip('Chemin optimal (Dijkstra)').addTo(layers.dij);
      }
    }
    function clearTrip() {
      stop();
      A = B = env = cands = dijPath = null;
      Object.values(layers).forEach((l) => l.clearLayers());
      $('result').hidden = true;
      ['playBtn', 'stepBtn', 'restartBtn'].forEach((id) => { $(id).disabled = true; });
      updateStats();
      renderTable();
    }
    function restart() {
      stop();
      env = new RoutingEnv(g, netFeatures, netNoUturn, netObjective);
      cands = env.reset(A, B);
      best = decide(net, cands);
      layers.path.clearLayers();
      $('result').hidden = true;
      ['playBtn', 'stepBtn', 'restartBtn'].forEach((id) => { $(id).disabled = false; });
      render();
    }

    function step() {
      if (!env || env.done) return false;
      const from = env.cur;
      const chosen = cands[best];
      env.step(chosen);
      L.polyline([ll(g, from), ll(g, env.cur)], { renderer, color: C1, weight: 4, opacity: 0.9, interactive: false }).addTo(layers.path);
      if (env.done) { cands = []; best = -1; finish(); return false; }
      cands = env.candidates();
      best = decide(net, cands);
      return true;
    }
    function render() {
      if (!env) return;
      drawCandidates(layers.cand, g, env.cur, cands, best, -1, false);
      updateStats();
      renderTable();
      if ($('follow').checked) {
        if (map.getZoom() < 16) map.setView(ll(g, env.cur), 16, { animate: false });
        else keepInView(ll(g, env.cur));
      } else keepInView(ll(g, env.cur));
    }
    function play() {
      if (timer) { stop(); return; }
      if (!env || env.done) restart();
      const sps = SPEEDS[+$('speed').value];
      const perTick = Math.max(1, Math.round(sps / 60));
      $('playBtn').textContent = '⏸ Pause';
      timer = setInterval(() => {
        let going = true;
        for (let i = 0; i < perTick && going; i++) going = step();
        render();
        if (!going) stop();
      }, 1000 / Math.min(sps, 60));
    }
    function stop() {
      if (timer) clearInterval(timer);
      timer = null;
      $('playBtn').textContent = '▶ Lancer';
    }
    function finish() {
      stop();
      layers.cand.clearLayers();
      const res = $('result');
      const agentLen = pathLength(g, env.path), optLen = pathLength(g, dijPath);
      const agentT = pathTime(g, env.path), optT = pathTime(g, dijPath);
      res.hidden = false;
      if (env.success) {
        res.className = 'result ok';
        res.innerHTML = `<b>✓ Arrivé en ${env.steps} étapes</b>Agent : ${km(agentLen)}, ${mins(agentT)}. Optimal : ${km(optLen)}, ${mins(optT)}. ` +
          (netObjective === 'time' ? `Temps : ${(agentT / optT).toFixed(2)}× l'optimal.` : `Distance : ${(agentLen / optLen).toFixed(2)}× l'optimal.`);
      } else {
        res.className = 'result ko';
        res.innerHTML = `<b>✗ Pas arrivé après ${env.steps} étapes</b>L'agent a atteint la limite de ${g.max_steps} étapes (boucle ou impasse). Il était à ${km(env.dist(env.cur, B))} de B.`;
      }
      updateStats();
    }
    function updateStats() {
      $('sStep').textContent = env ? `${env.steps} / ${g.max_steps}` : '–';
      $('sDist').textContent = env ? km(env.dist(env.cur, B)) : '–';
      $('sTravel').textContent = env ? km(pathLength(g, env.path)) : '–';
      $('sReward').textContent = env ? env.totalReward.toFixed(0) : '–';
    }
    function renderTable() {
      const body = $('candTable').tBodies[0];
      if (!env || !cands || !cands.length) {
        body.innerHTML = `<tr><td colspan="4" class="muted">${env ? 'Trajet terminé.' : 'Placez A et B pour commencer.'}</td></tr>`;
        return;
      }
      const qs = cands.map((c) => c.q), lo = Math.min(...qs), hi = Math.max(...qs);
      const order = cands.map((c, i) => i).sort((a, b) => cands[b].q - cands[a].q);
      body.innerHTML = order.map((i) => {
        const c = cands[i];
        const w = hi > lo ? 6 + 74 * (c.q - lo) / (hi - lo) : 80;
        const kind = c.level >= 0.8 ? 'grand axe' : c.level >= 0.4 ? 'secondaire' : 'rue';
        const tags = `<span class="tag">${kind} ${Math.round(c.speed)} km/h</span>` + (env.visited.has(c.node) ? '<span class="tag">déjà visitée</span>' : '') +
          (c.node === B ? '<span class="tag">arrivée</span>' : '') +
          (g.adj[c.node].every(([s]) => s === env.cur) ? '<span class="tag">impasse</span>' : '');
        return `<tr class="${i === best ? 'chosen' : ''}"><td>${Math.round(c.length)} m${tags}</td>` +
          `<td><span class="qbar" style="width:${w}px"></span>${c.q.toFixed(1)}</td>` +
          `<td>${c.progress >= 0 ? '+' : '−'}${Math.abs(Math.round(c.progress))} m</td>` +
          `<td>${i === best ? '← choisie' : ''}</td></tr>`;
      }).join('');
    }

    map.on('click', onClick);
    $('runSel').addEventListener('change', selectRun);
    $('modelSel').addEventListener('change', selectModel);
    $('playBtn').addEventListener('click', play);
    $('stepBtn').addEventListener('click', () => { stop(); step(); render(); });
    $('restartBtn').addEventListener('click', restart);
    $('clearBtn').addEventListener('click', () => { clearTrip(); $('driveHint').innerHTML = 'Cliquez sur la carte pour placer <b>A</b> (départ), puis <b>B</b> (arrivée).'; });
    $('randBtn').addEventListener('click', () => {
      if (!g || !g.test_pairs.length) return;
      const [a, b] = g.test_pairs[Math.floor(Math.random() * g.test_pairs.length)];
      setTrip(a, b);
      map.fitBounds(L.latLngBounds([ll(g, a), ll(g, b)]).pad(0.4));
    });
    $('showDij').addEventListener('change', drawDij);
    $('follow').addEventListener('change', () => {
      if ($('follow').checked && env) map.setView(ll(g, env.cur), 16);
      else if (A !== null && B !== null) map.fitBounds(L.latLngBounds([ll(g, A), ll(g, B)]).pad(0.3));
    });
    const speedLabel = () => {
      const v = SPEEDS[+$('speed').value];
      $('speedLbl').textContent = v >= 400 ? 'maximum' : v + ' pas/s';
    };
    $('speed').addEventListener('input', () => { speedLabel(); if (timer) { stop(); play(); } });
    speedLabel();
    return { show, hide, openRun };
  })();

  // ================================================================== B. LEARN
  const Learn = (() => {
    const layers = { trail: L.layerGroup(), cand: L.layerGroup(), pins: L.layerGroup(), area: L.layerGroup() };
    let g = null, gKey = null, cfg = null, status = 'idle', history = [];
    let areas = [], pickCenter = null;
    const SIZE_LABEL = { small: 'petite', medium: 'moyenne', full: 'zone entière' };
    let anim = null, pendingTrace = null, visible = false;

    function show() {
      visible = true;
      Object.values(layers).forEach((l) => l.addTo(map));
      showNetwork(gKey, g);
      if (g && status !== 'idle' && status !== 'done') fitGraph(g);
      else drawArea(true);
      drawChart();
      loadAreas();
    }
    function hide() { visible = false; Object.values(layers).forEach((l) => map.removeLayer(l)); }

    async function loadGraph() {
      const key = 'live:' + JSON.stringify([cfg.map, cfg.seed]);
      if (key === gKey && g) return;
      g = await getJSON('/api/live_graph');
      gKey = key;
      if (visible) { showNetwork(gKey, g); fitGraph(g); }
    }

    // --- stream
    function connect() {
      const es = new EventSource('/api/train/stream');
      es.onmessage = (m) => handle(JSON.parse(m.data));
      es.onerror = () => setStatusText('Connexion au serveur perdue… nouvelle tentative.');
    }
    async function handle(ev) {
      switch (ev.type) {
        case 'hello':
          cfg = ev.cfg; history = ev.history || [];
          setStatus(ev.status);
          if (cfg && ev.status !== 'idle' && ev.status !== 'loading') await loadGraph();
          if (ev.step_delay_ms > 0) { document.querySelector('input[value=live]').checked = true; $('delay').value = ev.step_delay_ms; syncMode(false); }
          drawChart(); updateStats();
          break;
        case 'status':
          setStatus(ev.status);
          break;
        case 'started':
          cfg = ev.cfg; history = [];
          layers.area.clearLayers();  // the training trail replaces the area preview
          await loadGraph();
          if (visible && g) fitGraph(g);  // zoom on the training area, even if it was loaded before
          drawChart(); updateStats();
          break;
        case 'episode':
          history.push(ev);
          updateStats();
          scheduleChart();
          break;
        case 'trace':
          if (!g) return;
          if (anim) pendingTrace = ev; else playTrace(ev);
          break;
        case 'ep_start':
          if (!g || !visible) return;
          stopAnim();
          startTrail(ev.start, ev.goal, ev.ep, ev.epsilon);
          break;
        case 'step':
          if (g && visible) drawStep(ev, true);
          break;
        case 'ep_end':
          if (g && visible) $('traceInfo').textContent += ev.success ? ' → arrivé ✓' : ' → pas arrivé ✗';
          break;
        case 'error':
          setStatusText('Erreur : ' + ev.message);
          break;
        case 'area_status':
          onAreaStatus(ev);
          break;
        case 'eval_progress':
        case 'eval_done':
        case 'eval_error':
          if (cfg && ev.run === cfg.run_name && status === 'evaluating' && ev.type === 'eval_progress')
            setStatusText(`Entraînement terminé. Évaluation sur les trajets de test… ${ev.done}/${ev.total || '?'}`);
          Results.onEval(ev);
          break;
      }
    }

    // --- drawing an episode
    function startTrail(start, goal, ep, eps) {
      layers.trail.clearLayers(); layers.cand.clearLayers(); layers.pins.clearLayers();
      pin(ll(g, start), 'A').addTo(layers.pins);
      pin(ll(g, goal), 'B').addTo(layers.pins);
      $('traceInfo').textContent = `Épisode ${ep} · exploration ε = ${(eps * 100).toFixed(1)} %`;
      keepInView(ll(g, start));
    }
    function drawStep(s, withCands) {
      const cands = s.c.map(([node, q]) => ({ node, q }));
      const chosen = cands.findIndex((c) => c.node === s.a);
      let best = 0;
      cands.forEach((c, i) => { if (c.q > cands[best].q) best = i; });
      L.polyline([ll(g, s.n), ll(g, s.a)], {
        renderer, color: s.x ? C2 : C1, weight: 4, opacity: 0.9, interactive: false,
      }).addTo(layers.trail);
      if (withCands) drawCandidates(layers.cand, g, s.n, cands, best, chosen, !!s.x);
      keepInView(ll(g, s.a));
    }
    function playTrace(tr) {
      if (!visible) return;
      const epEv = history.find((h) => h.ep === tr.ep);
      startTrail(tr.start, tr.goal, tr.ep, epEv ? epEv.epsilon : 0);
      const n = tr.steps.length;
      const sps = Math.min(120, Math.max(25, n / 4)); // whole episode in about 4 s
      let i = 0;
      anim = setInterval(() => {
        const per = Math.max(1, Math.round(sps / 50));
        for (let k = 0; k < per && i < n; k++, i++) drawStep(tr.steps[i], k === per - 1 || i === n - 1);
        const live = history.length ? history[history.length - 1].ep : tr.ep;
        $('traceInfo').textContent = `Épisode ${tr.ep} (rejoué, l'entraînement est à l'épisode ${live}) · étape ${i}/${n}` +
          (i >= n ? (tr.success ? ' → arrivé ✓' : ' → pas arrivé ✗') : '');
        if (i >= n) {
          stopAnim();
          layers.cand.clearLayers();
          if (pendingTrace) { const p = pendingTrace; pendingTrace = null; setTimeout(() => playTrace(p), 600); }
        }
      }, 1000 / Math.min(sps, 50));
    }
    function stopAnim() { if (anim) clearInterval(anim); anim = null; }

    // --- stats & chart
    function ma(arr, key, w) {
      const out = []; let s = 0;
      arr.forEach((h, i) => { s += h[key]; if (i >= w) s -= arr[i - w][key]; out.push(s / Math.min(i + 1, w)); });
      return out;
    }
    function updateStats() {
      const last = history[history.length - 1];
      const succ = ma(history.slice(-50), 'success', 50).pop();
      $('lEp').textContent = last ? `${last.ep} / ${cfg ? cfg.episodes : '?'}` : '–';
      $('lSucc').textContent = last ? Math.round(succ * 100) + ' %' : '–';
      $('lEps').textContent = last ? (last.epsilon * 100).toFixed(1) + ' %' : '–';
      $('lLoss').textContent = last ? last.loss.toFixed(2) : '–';
      $('epTable').tBodies[0].innerHTML = history.slice(-20).reverse().map((h) =>
        `<tr><td>${h.ep}</td><td>${h.success ? '✓ arrivé' : '✗ pas arrivé'}</td><td>${h.steps}</td><td>${h.reward.toFixed(0)}</td><td>${(h.epsilon * 100).toFixed(1)} %</td></tr>`).join('');
    }
    let chartQueued = false;
    function scheduleChart() {
      if (chartQueued) return;
      chartQueued = true;
      requestAnimationFrame(() => { chartQueued = false; drawChart(); });
    }
    const PAD = { l: 34, r: 8, t: 8, b: 22 };
    let succMA = [], hover = null;
    function drawChart() {
      if (!visible) return;
      const cv = $('chart'), dpr = window.devicePixelRatio || 1;
      const W = cv.clientWidth, H = 190;
      cv.width = W * dpr; cv.height = H * dpr;
      const ctx = cv.getContext('2d');
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, W, H);
      const total = cfg ? cfg.episodes : 100;
      const x = (ep) => PAD.l + (W - PAD.l - PAD.r) * (ep / total);
      const y = (v) => PAD.t + (H - PAD.t - PAD.b) * (1 - v);
      // grid + axis labels (recessive)
      ctx.font = '11px system-ui, sans-serif'; ctx.fillStyle = '#7a7974'; ctx.strokeStyle = '#ecebe6'; ctx.lineWidth = 1;
      [0, 0.25, 0.5, 0.75, 1].forEach((v) => {
        ctx.beginPath(); ctx.moveTo(PAD.l, y(v) + 0.5); ctx.lineTo(W - PAD.r, y(v) + 0.5); ctx.stroke();
        ctx.textAlign = 'right'; ctx.fillText(Math.round(v * 100) + ' %', PAD.l - 4, y(v) + 4);
      });
      ctx.textAlign = 'left'; ctx.fillText('0', PAD.l, H - 6);
      ctx.textAlign = 'right'; ctx.fillText(total + ' épisodes', W - PAD.r, H - 6);
      if (!history.length) {
        ctx.textAlign = 'center'; ctx.fillText('Démarrez un entraînement pour voir la courbe', W / 2, H / 2);
        return;
      }
      succMA = ma(history, 'success', 50);
      const line = (vals, color, dash) => {
        ctx.beginPath(); ctx.setLineDash(dash); ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.lineJoin = 'round';
        vals.forEach((v, i) => { const px = x(history[i].ep), py = y(v); i ? ctx.lineTo(px, py) : ctx.moveTo(px, py); });
        ctx.stroke(); ctx.setLineDash([]);
      };
      line(history.map((h) => h.epsilon), C2, [5, 4]);
      line(succMA, C1, []);
      // end-of-line direct label for the success series
      const lastI = history.length - 1;
      ctx.fillStyle = INK; ctx.textAlign = 'left'; ctx.font = '600 11px system-ui, sans-serif';
      const lx = Math.min(x(history[lastI].ep) + 4, W - PAD.r - 30);
      ctx.fillText(Math.round(succMA[lastI] * 100) + ' %', lx, Math.max(12, y(succMA[lastI]) - 6));
      if (hover !== null && history[hover]) {
        const px = x(history[hover].ep);
        ctx.strokeStyle = '#b5b4ae'; ctx.lineWidth = 1;
        ctx.beginPath(); ctx.moveTo(px + 0.5, PAD.t); ctx.lineTo(px + 0.5, H - PAD.b); ctx.stroke();
        [[succMA[hover], C1], [history[hover].epsilon, C2]].forEach(([v, c]) => {
          ctx.beginPath(); ctx.arc(px, y(v), 4.5, 0, Math.PI * 2);
          ctx.fillStyle = c; ctx.fill(); ctx.strokeStyle = '#fff'; ctx.lineWidth = 2; ctx.stroke();
        });
      }
    }
    $('chart').addEventListener('mousemove', (e) => {
      if (!history.length || !cfg) return;
      const r = e.target.getBoundingClientRect();
      const ep = ((e.clientX - r.left - PAD.l) / (r.width - PAD.l - PAD.r)) * cfg.episodes;
      let i = history.findIndex((h) => h.ep >= ep);
      if (i < 0) i = history.length - 1;
      hover = i;
      drawChart();
      const tip = $('chartTip'), h = history[i];
      tip.hidden = false;
      tip.innerHTML = `<b>Épisode ${h.ep}</b><br>Succès (50 derniers) : ${Math.round(succMA[i] * 100)} %<br>Exploration ε : ${(h.epsilon * 100).toFixed(1)} %`;
      const left = Math.min(e.clientX - r.left + 12, r.width - tip.offsetWidth - 4);
      tip.style.left = left + 'px'; tip.style.top = '8px';
    });
    $('chart').addEventListener('mouseleave', () => { hover = null; $('chartTip').hidden = true; drawChart(); });
    window.addEventListener('resize', scheduleChart);

    // --- controls
    function setStatus(s) {
      status = s;
      const running = s === 'running' || s === 'paused' || s === 'loading' || s === 'evaluating';
      if (s === 'done' || s === 'idle') suggestName();
      $('learnSetup').hidden = running;
      $('learnCtl').hidden = !running;
      $('pauseBtn').textContent = s === 'paused' ? '▶ Reprendre' : '⏸ Pause';
      $('pauseBtn').disabled = s === 'loading' || s === 'evaluating';
      $('stopBtn').disabled = s === 'evaluating';
      const txt = {
        idle: 'Aucun entraînement en cours.',
        loading: 'Chargement de la carte et des trajets…',
        running: `Entraînement en cours · ${cfg ? areaLabel(cfg.city) + ' · carte ' + (SIZE_LABEL[cfg.size] || cfg.size) + ' · objectif : ' + (OBJ_LABEL[cfg.objective] || 'le plus court') : ''} · l'agent voit : ${featText(cfg && cfg.features)}${cfg && cfg.no_uturn ? ' · sans demi-tour' : ''}.`,
        paused: 'En pause.',
        evaluating: 'Entraînement terminé. Évaluation sur les trajets de test…',
        done: cfg ? `Terminé : « ${cfg.run_name} » est sauvegardé et évalué. Voir l'onglet C ou le faire conduire dans l'onglet A.` : 'Terminé.',
      }[s];
      setStatusText(txt || s);
    }
    function setStatusText(t) { $('learnStatus').textContent = t; }
    function syncMode(send = true) {
      const live = document.querySelector('input[name=mode]:checked').value === 'live';
      $('delayWrap').hidden = !live;
      $('delayLbl').textContent = $('delay').value + ' ms';
      if (send) post('/api/train/control', { step_delay_ms: live ? +$('delay').value : 0 });
    }
    $('trainBtn').addEventListener('click', async () => {
      const features = [...document.querySelectorAll('input[name=feat]:checked')].map((x) => x.value);
      const name = $('runName').value.trim();
      if (!/^[A-Za-z0-9_-]{1,40}$/.test(name)) { setStatusText('Nom de run invalide : lettres, chiffres, _ et - uniquement.'); return; }
      if (!$('areaSel').value) { setStatusText('Choisissez une zone.'); return; }
      const objective = document.querySelector('input[name=objective]:checked').value;
      const r = await post('/api/train/start', { map: `${$('areaSel').value}:${$('sizeSel').value}`, episodes: +$('epIn').value, n_pairs: +$('pairsIn').value, objective,
        features, no_uturn: $('noUturn').checked, run_name: name });
      if (r.error) setStatusText('Erreur : ' + r.error);
    });
    $('pauseBtn').addEventListener('click', () => post('/api/train/control', { action: status === 'paused' ? 'resume' : 'pause' }));
    $('stopBtn').addEventListener('click', () => post('/api/train/control', { action: 'stop' }));
    document.querySelectorAll('input[name=mode]').forEach((r) => r.addEventListener('change', () => syncMode()));
    $('delay').addEventListener('input', () => syncMode());

    function suggestName() {
      const d = new Date(), z = (n) => String(n).padStart(2, '0');
      const area = ($('areaSel').value || 'zone').slice(0, 20);
      $('runName').value = `${area}_${$('sizeSel').value}_${z(d.getMonth() + 1)}${z(d.getDate())}_${z(d.getHours())}${z(d.getMinutes())}`;
    }
    $('sizeSel').addEventListener('change', suggestName);

    // --- areas: choose, add (by name or on the map), delete
    const areaLabel = (id) => (areas.find((a) => a.id === id) || {}).label || id;
    async function loadAreas(selectId) {
      areas = await getJSON('/api/areas');
      const prev = selectId || $('areaSel').value || 'tunis';
      $('areaSel').innerHTML = areas.map((a) => `<option value="${a.id}">${a.label}${a.nodes ? ` · ${a.nodes.toLocaleString('fr')} intersections` : ''}</option>`).join('');
      $('areaSel').value = areas.some((a) => a.id === prev) ? prev : 'tunis';
      areaChanged(!!selectId);
    }
    function areaChanged(fit) {
      const a = areas.find((x) => x.id === $('areaSel').value);
      if (!a) return;
      $('delAreaBtn').hidden = a.builtin;
      $('areaInfo').textContent = a.kind === 'point'
        ? `Cercle de ${(a.radius_m / 1000).toFixed(1)} km${a.place ? ' autour de ' + a.place : ''}.`
        : `${a.place}${a.km2 ? ` · ${a.km2} km²` : ''}.`;
      if (a.nodes && a.nodes <= 600) $('sizeSel').value = 'full';
      suggestName();
      if (visible && (status === 'idle' || status === 'done')) { drawArea(fit !== false); loadPreview(a); }
    }
    let previewId = null, previewLayer = null;
    async function loadPreview(a) {
      if (previewId === a.id) return;
      previewId = a.id;
      $('areaSummary').hidden = true;
      const p = await getJSON('/api/area_preview?id=' + encodeURIComponent(a.id));
      if (previewId !== a.id) return;
      const groups = [[], [], []];
      p.segments.forEach(([la1, lo1, la2, lo2, c]) => groups[c].push([[la1, lo1], [la2, lo2]]));
      previewLayer = L.layerGroup([
        L.polyline(groups[2], { renderer, color: '#a8a7a1', weight: 1, opacity: 0.8, interactive: false }),
        L.polyline(groups[1], { renderer, color: '#5b9be8', weight: 2, opacity: 0.9, interactive: false }),
        L.polyline(groups[0], { renderer, color: '#184f95', weight: 3.5, opacity: 0.95, interactive: false }),
      ]);
      const s = p.stats, names = { main: 'Grands axes', secondary: 'Routes secondaires', local: 'Rues locales' };
      $('asNodes').textContent = s.nodes.toLocaleString('fr');
      $('asKm').textContent = Math.round(s.km_total).toLocaleString('fr');
      const top = Math.max(...Object.values(s.km_by_class));
      $('asClasses').tBodies[0].innerHTML = ['main', 'secondary', 'local'].map((k) =>
        `<tr><td>${names[k]}</td><td><span class="bar" style="width:${Math.max(2, 90 * s.km_by_class[k] / top)}px"></span>${Math.round(s.km_by_class[k])} km</td><td>${Math.round(100 * s.km_by_class[k] / s.km_total)} %</td></tr>`).join('');
      $('areaSummary').hidden = false;
      drawArea(false);
    }
    function drawArea(fit) {
      layers.area.clearLayers();
      if (previewLayer && previewId === $('areaSel').value && !pickCenter) previewLayer.addTo(layers.area);
      const a = areas.find((x) => x.id === $('areaSel').value);
      if (pickCenter) {
        L.circle(pickCenter, { radius: +$('radiusIn').value, color: C1, weight: 2, fillOpacity: 0.06, interactive: false }).addTo(layers.area);
        L.circleMarker(pickCenter, { radius: 5, color: '#fff', weight: 2, fillColor: C1, fillOpacity: 1, interactive: false }).addTo(layers.area);
        return;
      }
      if (!a) return;
      let shape;
      if (a.kind === 'point' && a.center) shape = L.circle(a.center, { radius: a.radius_m });
      else if (a.bbox) shape = L.rectangle([[a.bbox[0], a.bbox[1]], [a.bbox[2], a.bbox[3]]]);
      if (shape) {
        shape.setStyle({ color: C1, weight: 2, fillOpacity: 0.05, dashArray: '6 6', interactive: false }).addTo(layers.area);
        if (fit) map.fitBounds(shape.getBounds(), { padding: [30, 30] });
      } else if (fit && a.center) map.setView(a.center, 12);
    }
    function areaKind() { return document.querySelector('input[name=areaKind]:checked').value; }
    function areaStatus(text) { $('areaStatus').hidden = !text; $('areaStatus').textContent = text || ''; }
    $('areaSel').addEventListener('change', () => areaChanged(true));
    $('addAreaBtn').addEventListener('click', () => { $('areaForm').hidden = false; $('addAreaBtn').hidden = true; });
    $('cancelAreaBtn').addEventListener('click', () => {
      $('areaForm').hidden = true; $('addAreaBtn').hidden = false; pickCenter = null; drawArea(false);
    });
    document.querySelectorAll('input[name=areaKind]').forEach((r) => r.addEventListener('change', () => {
      $('areaByName').hidden = areaKind() !== 'place';
      $('areaByPoint').hidden = areaKind() !== 'point';
      if (areaKind() !== 'point') { pickCenter = null; drawArea(false); }
    }));
    $('radiusIn').addEventListener('input', () => {
      $('radiusLbl').textContent = (+$('radiusIn').value / 1000).toFixed(1).replace('.', ',') + ' km';
      drawArea(false);
    });
    map.on('click', (e) => {
      if (activeTab !== 'learn' || $('areaForm').hidden || areaKind() !== 'point') return;
      pickCenter = [e.latlng.lat, e.latlng.lng];
      $('pointHint').textContent = `Centre : ${pickCenter[0].toFixed(4)}, ${pickCenter[1].toFixed(4)}. Cliquez ailleurs pour le déplacer.`;
      drawArea(false);
    });
    $('dlAreaBtn').addEventListener('click', async () => {
      const body = { kind: areaKind(), label: $('areaLabelIn').value };
      if (body.kind === 'place') {
        body.name = $('placeIn').value.trim();
        if (!body.name) { areaStatus('Tapez un nom de lieu, par exemple « La Marsa, Tunisia ».'); return; }
      } else {
        if (!pickCenter) { areaStatus('Cliquez d\'abord sur la carte pour placer le centre.'); return; }
        [body.lat, body.lon] = pickCenter;
        body.radius_m = +$('radiusIn').value;
      }
      const r = await post('/api/areas/add', body);
      if (r.error) areaStatus('Erreur : ' + r.error);
    });
    $('delAreaBtn').addEventListener('click', async () => {
      const a = areas.find((x) => x.id === $('areaSel').value);
      if (!a || !confirm(`Supprimer la zone « ${a.label} » et sa carte téléchargée ?`)) return;
      const r = await post('/api/areas/delete', { id: a.id });
      if (r.error) areaStatus('Erreur : ' + r.error); else { areaStatus(''); loadAreas('tunis'); }
    });
    // Download progress: OpenStreetMap does not announce the size, so the bar follows the steps
    // and creeps forward during the long download step; elapsed time is shown.
    const STAGES = { geocode: [0, 10, 1], download: [10, 85, 2], stats: [85, 95, 3], save: [95, 100, 4] };
    let dl = null;
    function setProgress(pct, text, done) {
      $('areaProgress').hidden = false;
      $('areaFill').style.width = pct + '%';
      $('areaFill').parentElement.setAttribute('aria-valuenow', Math.round(pct));
      $('areaFill').parentElement.classList.toggle('done', !!done);
      $('areaStep').textContent = text;
    }
    function startTicker() {
      clearInterval(dl && dl.timer);
      dl = { start: Date.now(), stageStart: Date.now(), stage: 'geocode', text: 'Démarrage…' };
      dl.timer = setInterval(() => {
        const [lo, hi, n] = STAGES[dl.stage];
        const t = (Date.now() - dl.stageStart) / 1000;
        const pct = dl.stage === 'download' ? lo + (hi - lo) * (1 - Math.exp(-t / 25)) : lo;
        const total = Math.round((Date.now() - dl.start) / 1000);
        setProgress(pct, `Étape ${n}/4 · ${dl.text}… ${total} s`);
      }, 400);
    }
    function onAreaStatus(ev) {
      $('dlAreaBtn').disabled = ev.state === 'downloading' || ev.state === 'progress';
      if (ev.state === 'downloading') { areaStatus(''); startTicker(); }
      else if (ev.state === 'progress') {
        if (!dl) startTicker();
        if (dl.stage !== ev.stage) { dl.stage = ev.stage; dl.stageStart = Date.now(); }
        dl.text = ev.text;
      } else if (ev.state === 'error') {
        clearInterval(dl && dl.timer); dl = null; $('areaProgress').hidden = true;
        areaStatus(`Échec pour « ${ev.label} » : ${ev.message}`);
      } else {
        const total = dl ? Math.round((Date.now() - dl.start) / 1000) : 0;
        clearInterval(dl && dl.timer); dl = null;
        setProgress(100, `Terminé en ${total} s`, true);
        setTimeout(() => { $('areaProgress').hidden = true; }, 4000);
        areaStatus(`Zone « ${ev.area.label} » prête : ${ev.area.nodes.toLocaleString('fr')} intersections.`);
        $('areaForm').hidden = true; $('addAreaBtn').hidden = false; pickCenter = null;
        $('placeIn').value = ''; $('areaLabelIn').value = '';
        loadAreas(ev.area.id);
      }
    }
    suggestName();

    connect();
    return { show, hide };
  })();

  // ================================================================== C. RESULTS
  const Results = (() => {
    let runs = [], selected = null, evalState = {};
    const pct = (v) => (v === null || v === undefined ? '–' : Math.round(v * 100) + ' %');
    const sizeLabel = (r) => `${r.area_label || r.city}${r.nodes >= 100000 ? ' · zone entière' : ` · ${r.nodes} nœuds`}`;

    async function show() {
      runs = await getJSON('/api/runs');
      runs.sort((a, b) => b.created - a.created);
      renderTable();
      if (selected && runs.some((r) => r.run === selected)) select(selected);
      else if (runs.length) select(runs[0].run);
      else $('runDetail').hidden = true;
    }
    function renderTable() {
      const body = $('runsTable').tBodies[0];
      if (!runs.length) { body.innerHTML = '<tr><td colspan="4" class="muted">Aucun run. Entraînez un modèle dans l\'onglet B.</td></tr>'; return; }
      body.innerHTML = runs.map((r) => {
        const s = r.summary, ev = evalState[r.run];
        const succ = ev && !ev.finished ? `évaluation… ${ev.done}/${ev.total || '?'}` : s ? `${pct(s.rl_success_rate)} <small>${s.rl_success_count}/${s.total_test_pairs}</small>` : '<span class="muted">non évalué</span>';
        const ratio = !s ? '–' : r.objective === 'time'
          ? (s.median_time_ratio ? s.median_time_ratio.toFixed(2) + '× <small>temps</small>' : '–')
          : (s.median_distance_ratio ? s.median_distance_ratio.toFixed(2) + '× <small>distance</small>' : '–');
        return `<tr data-run="${r.run}" class="${r.run === selected ? 'sel' : ''}"><td><b>${r.run}</b><small>${sizeLabel(r)} · ${r.episodes} ép. · ${r.features.length} vue(s)${r.no_uturn ? ' · sans demi-tour' : ''}</small></td>` +
          `<td>${succ}</td><td>${ratio}</td><td>›</td></tr>`;
      }).join('');
      body.querySelectorAll('tr[data-run]').forEach((tr) => tr.addEventListener('click', () => select(tr.dataset.run)));
    }
    async function select(name) {
      selected = name;
      renderTable();
      const d = await getJSON('/api/results?run=' + encodeURIComponent(name));
      const r = runs.find((x) => x.run === name);
      $('runDetail').hidden = false;
      $('rdMsg').hidden = true;
      $('rdTitle').textContent = name;
      $('rdSees').innerHTML = `${sizeLabel(r)} · objectif : <b>${OBJ_LABEL[d.cfg.objective] || 'le plus court (ancienne récompense)'}</b> · l'agent voit : <b>${featText(d.cfg.features)}</b>${d.cfg.no_uturn ? ' · demi-tour immédiat interdit' : ''}`;
      const s = d.summary;
      const tile = (label, value) => `<div><span>${label}</span><b>${value}</b></div>`;
      $('rdStats').innerHTML = s ? [
        tile('Succès test', `${pct(s.rl_success_rate)} (${s.rl_success_count}/${s.total_test_pairs})`),
        tile('Longueur vs optimal (médiane)', s.median_distance_ratio ? s.median_distance_ratio.toFixed(2) + '×' : '–'),
        tile('Temps vs optimal (médiane)', s.median_time_ratio ? s.median_time_ratio.toFixed(2) + '×' : '–'),
        tile('Distance moyenne agent', s.rl_avg_distance_km ? s.rl_avg_distance_km.toFixed(2) + ' km' : '–'),
        tile('Distance moyenne optimale', s.dijkstra_avg_distance_km ? s.dijkstra_avg_distance_km.toFixed(2) + ' km' : '–'),
        tile('Succès en fin d\'entraînement', d.training ? pct(d.training.final_success) : '–'),
        tile('Épisodes · trajets', `${d.cfg.episodes} · ${d.cfg.n_pairs || '?'}`),
      ].join('') : '<p class="muted">Pas encore évalué. Cliquez sur « Réévaluer ».</p>';
      $('rdBins').tBodies[0].innerHTML = d.bins.length ? d.bins.map((b) =>
        `<tr><td>${b.lo_km} – ${b.hi_km} km</td><td>${b.n}</td><td><span class="bar" style="width:${Math.max(2, b.success * 90)}px"></span>${pct(b.success)}</td></tr>`).join('')
        : '<tr><td colspan="3" class="muted">–</td></tr>';
      $('rdEval').textContent = s ? 'Réévaluer' : 'Évaluer';
    }
    function msg(t) { $('rdMsg').hidden = false; $('rdMsg').textContent = t; }
    function onEval(ev) {
      if (ev.type === 'eval_progress') evalState[ev.run] = { done: ev.done, total: ev.total };
      else {
        evalState[ev.run] = { finished: true };
        if (ev.type === 'eval_done') selected = ev.run;  // show the run that just finished
        if (ev.type === 'eval_error' && ev.run === selected) msg('Erreur : ' + ev.message);
      }
      if (activeTab !== 'results') return;
      if (ev.type === 'eval_progress') renderTable();
      else show();
    }
    $('rdDrive').addEventListener('click', () => { Drive.openRun(selected); openTab('drive'); });
    $('rdEval').addEventListener('click', async () => {
      const r = await post('/api/runs/evaluate', { run: selected });
      if (r.error) msg('Erreur : ' + r.error); else { evalState[selected] = { done: 0, total: 0 }; renderTable(); }
    });
    $('rdDelete').addEventListener('click', async () => {
      if (!confirm(`Supprimer définitivement le run « ${selected} » (modèle et résultats) ? Cette action est irréversible.`)) return;
      const r = await post('/api/runs/delete', { run: selected });
      if (r.error) { msg('Erreur : ' + r.error); return; }
      selected = null;
      show();
    });
    return { show, onEval };
  })();

  Drive.show();
})();
