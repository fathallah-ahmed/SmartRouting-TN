// Checks that web/agent.js drives exactly like the Python agent.
// Usage: start `python src/live_server.py`, then
//   node tools/check_js_agent.js <run> [port]
// It replays the run's test pairs with the final model and compares each route with
// results/<run>/evaluation_results_paths.json written by src/evaluate.py.
const fs = require('fs');
const path = require('path');
const { QNet, RoutingEnv, decide } = require('../web/agent.js');

async function main() {
  const run = process.argv[2] || 'full_1000';
  const port = process.argv[3] || 8000;
  const base = `http://localhost:${port}`;
  const graph = await (await fetch(`${base}/api/graph?run=${run}`)).json();
  const modelJson = await (await fetch(`${base}/api/model?run=${run}&name=final_model`)).json();
  const net = new QNet(modelJson);
  console.log(`features: ${JSON.stringify(modelJson.features || [])}, no_uturn: ${!!modelJson.no_uturn}`);
  const expected = JSON.parse(fs.readFileSync(
    path.join(__dirname, '..', 'results', run, 'evaluation_results_paths.json'), 'utf8'));
  const idx = new Map(graph.ids.map((id, i) => [id, i]));

  let same = 0, successJs = 0;
  for (const e of expected) {
    const env = new RoutingEnv(graph, modelJson.features, modelJson.no_uturn, modelJson.objective);
    let cands = env.reset(idx.get(e.start), idx.get(e.goal));
    while (!env.done) {
      const c = cands[decide(net, cands)];
      env.step(c);
      cands = env.candidates();
    }
    const jsPath = env.path.map((i) => graph.ids[i]);
    if (JSON.stringify(jsPath) === JSON.stringify(e.rl_path)) same++;
    if (env.success) successJs++;
  }
  const pySuccess = expected.filter((e) => e.rl_success).length;
  console.log(`identical routes: ${same}/${expected.length}`);
  console.log(`success JS ${successJs}/${expected.length}, Python ${pySuccess}/${expected.length}`);
  process.exit(same === expected.length ? 0 : 1);
}
main().catch((e) => { console.error(e); process.exit(2); });
