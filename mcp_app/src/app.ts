import {
  App,
  applyDocumentTheme,
  applyHostStyleVariables,
} from '@modelcontextprotocol/ext-apps';

interface LeaderboardRow {
  model: string;
  paradigm: string;
  mode: string;
  on_prem_phi_safe: boolean;
  auroc: number | null;
  pr_auc: number | null;
  f1_05?: number | null;
  ['f1_0.5']?: number | null;
  brier_raw: number | null;
  brier_cal: number | null;
  ece_raw: number | null;
  ece_cal: number | null;
  aa_decision_score: number | null;
  all_pass_visit_acc: number | null;
  mae_all: number | null;
  rmse_all: number | null;
  mae_normal: number | null;
  mae_surge_d10: number | null;
  net_benefit_030?: number | null;
  ['net_benefit_0.30']?: number | null;
  latency_ms: number | null;
  cost_usd_10k: number | null;
}

interface BenchmarkPayload {
  available_runs: string[];
  active_run: string;
  cohort_summary: {
    n_test: number;
    n_val: number;
    prevalence_gt4hr: number;
    dataset_label: string;
  };
  leaderboard: LeaderboardRow[];
  interval_comparison: Array<Record<string, any>>;
  counterfactual: Record<string, any>;
  statistical_tests: Record<string, any>;
  track_b_summary: Record<string, any>;
  subgroup_fairness: Array<Record<string, any>>;
  waittime: Record<string, any> | null;
  live_ollama: Record<string, any> | null;
}

const app = new App({ name: 'ED Flow Benchmark', version: '3.2.0' }, {});

let state: BenchmarkPayload | null = null;
let plotsCache: Record<string, Array<{ title: string; filename: string; data_uri: string }>> = {};
let activeTab = 'overview';
let sortKey = 'auroc';
let sortDesc = true;
let filterText = '';
let filterParadigm = 'ALL';
let filterPhiOnly = false;
let liveScoreRes: Record<string, any> | null = null;
let liveScoreErr = '';
let liveScoreBusy = false;
let simWhatIfRes: Record<string, any> | null = null;
let simWhatIfErr = '';
let simWhatIfBusy = false;
let plotsBusy = false;

const TABS = [
  { id: 'overview', label: 'Overview & Calibration' },
  { id: 'leaderboard', label: '32-Model Leaderboard & Pareto' },
  { id: 'ollama', label: 'Live Ollama & AA-Symmetry' },
  { id: 'sandbox', label: 'Live Triage & SimPy Sandbox' },
  { id: 'waittime', label: 'WAITTIME, Fairness & Plots' },
];

function esc(v: unknown): string {
  return String(v ?? '')
    .replace(/&/g, '&amp;')
    .replace(/</g, '&lt;')
    .replace(/>/g, '&gt;')
    .replace(/"/g, '&quot;');
}

function fmt(v: unknown, dec = 2): string {
  if (v === null || v === undefined || Number.isNaN(Number(v))) return '—';
  return Number(v).toFixed(dec);
}

function pillClass(flag: boolean | string): string {
  if (flag === true || flag === 'AUTO_STANDARD' || flag === 'native' || flag === 'live_ollama') return 'pill good';
  if (flag === 'HUMAN_REVIEW_BAND' || flag === 'fallback') return 'pill warn';
  return 'pill bad';
}

function syncCapabilities(): void {
  const caps = app.getHostCapabilities();
  const btnChat = document.getElementById('btn-chat');
  const btnCtx = document.getElementById('btn-context');
  if (btnChat) btnChat.classList.toggle('hidden', !caps?.message);
  if (btnCtx) btnCtx.classList.toggle('hidden', !caps?.updateModelContext);
}

function updateHeader(): void {
  const meta = document.getElementById('meta-line');
  const sel = document.getElementById('run-select') as HTMLSelectElement | null;
  if (!state) return;
  if (meta) {
    const cs = state.cohort_summary;
    meta.textContent = `${cs.dataset_label} | n_test=${cs.n_test} | n_val=${cs.n_val} | >4h prevalence=${fmt(cs.prevalence_gt4hr * 100, 1)}% | ${state.leaderboard.length} Track A models`;
  }
  if (sel) {
    sel.innerHTML = state.available_runs
      .map((r) => `<option value="${esc(r)}" ${r === state?.active_run ? 'selected' : ''}>${esc(r)}</option>`)
      .join('');
  }
}

function renderTabs(): void {
  const el = document.getElementById('tabs');
  if (!el) return;
  el.innerHTML = TABS.map(
    (t) => `<button type="button" class="tab ${t.id === activeTab ? 'active' : ''}" data-tab="${t.id}">${esc(t.label)}</button>`
  ).join('');
  el.querySelectorAll('button[data-tab]').forEach((b) => {
    b.addEventListener('click', () => {
      activeTab = (b as HTMLElement).dataset.tab || 'overview';
      renderAll();
    });
  });
}

function renderOverview(): string {
  if (!state) return '<div class="card">Waiting for benchmark payload...</div>';
  const sortedByAuc = [...state.leaderboard].filter((r) => r.auroc !== null).sort((a, b) => (b.auroc ?? 0) - (a.auroc ?? 0));
  const top = sortedByAuc[0];
  const topAa = [...state.leaderboard].sort((a, b) => (b.aa_decision_score ?? 0) - (a.aa_decision_score ?? 0))[0];
  const cf = state.counterfactual || {};
  const ope = cf.offline_rl_dr_ope || {};
  const baseSim = cf.baseline_main_beds || cf.baseline_32_main_beds || {};
  const cqr = (state.interval_comparison || [])[0] || {};
  const tests = state.statistical_tests || {};

  return `
    <div class="grid g4">
      <div class="card">
        <div class="card-title">Top Discrimination (AUROC)</div>
        <div class="kpi-val">${fmt(top?.auroc, 4)}</div>
        <div class="kpi-note">${esc(top?.model)} (PR-AUC ${fmt(top?.pr_auc, 4)})</div>
      </div>
      <div class="card">
        <div class="card-title">Top AA Decision Score</div>
        <div class="kpi-val">${fmt(topAa?.aa_decision_score, 2)}</div>
        <div class="kpi-note">${esc(topAa?.model)} | Brier Cal ${fmt(topAa?.brier_cal, 4)}</div>
      </div>
      <div class="card">
        <div class="card-title">Calibrated SimPy Capacity</div>
        <div class="kpi-val">${cf.calibrated_n_ed_beds ?? '32'} beds</div>
        <div class="kpi-note">Mean Wait ${fmt(baseSim.mean_wait_min, 1)}m | LWBS ${fmt((baseSim.lwbs_rate ?? 0) * 100, 2)}%</div>
      </div>
      <div class="card">
        <div class="card-title">MAPIE CQR Coverage (90%)</div>
        <div class="kpi-val">${fmt((cqr.empirical_coverage_all ?? 0) * 100, 2)}%</div>
        <div class="kpi-note">Surge D10: ${fmt((cqr.empirical_coverage_surge_d10 ?? 0) * 100, 2)}% (width ${fmt(cqr.mean_width_min_surge_d10, 0)}m)</div>
      </div>
    </div>

    <div class="grid g2">
      <div class="card">
        <div class="card-title">Capacity Calibration Impact (NHAMCS 2022) & Offline RL OPE</div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Metric</th><th>32 Beds (Uncalibrated)</th><th>51 Beds (Calibrated rho=0.82)</th></tr></thead>
            <tbody>
              <tr><td>SimPy Mean Wait / LWBS</td><td>4,781.74 min / 27.85%</td><td>20.60 min / 7.38%</td></tr>
              <tr><td>SimPy_DES_PM4Py MAE / AUROC</td><td>7,802.61 min / 0.5574</td><td>190.24 min / 0.6105</td></tr>
              <tr><td>d3rlpy DiscreteCQL OPE Lift</td><td>-52.18 (saturated)</td><td>+0.630 (current run: ${fmt(ope.estimated_reward_lift, 3)})</td></tr>
              <tr><td>System-1 Mock Suite AUROC</td><td>0.5000 (queue saturated)</td><td>0.6165 (un-saturated)</td></tr>
            </tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-title">Formal Statistical Hypothesis Tests (Active Run)</div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Comparison</th><th>Test</th><th>Statistic</th><th>p-value</th></tr></thead>
            <tbody>
              ${Object.entries(tests).map(([k, v]: [string, any]) => {
                const stat = v.z_stat ?? v.dm_hln_stat ?? v.lrt_chi2_df1 ?? 0;
                const pv = v.p_value ?? v.lrt_p_value ?? 1;
                return `<tr><td>${esc(k)}</td><td>${esc(v.loss ? 'Modified DM' : (v.lrt_chi2_df1 !== undefined ? 'Nested LRT' : 'DeLong'))}</td><td>${fmt(stat, 3)}</td><td>${fmt(pv, 4)}</td></tr>`;
              }).join('')}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;
}

function renderParetoSvg(rows: LeaderboardRow[]): string {
  const valid = rows.filter((r) => (r.latency_ms ?? 0) > 0 && r.aa_decision_score !== null);
  if (!valid.length) return '';
  const W = 720, H = 260, pad = { l: 48, r: 24, t: 18, b: 34 };
  const xs = valid.map((r) => Math.log10(Math.max(0.03, r.latency_ms ?? 1)));
  const ys = valid.map((r) => r.aa_decision_score ?? 50);
  const minX = Math.min(...xs) - 0.15, maxX = Math.max(...xs) + 0.15;
  const minY = Math.min(...ys) - 1.5, maxY = Math.max(...ys) + 1.5;
  const sx = (lx: number) => pad.l + ((lx - minX) / Math.max(maxX - minX, 0.1)) * (W - pad.l - pad.r);
  const sy = (y: number) => H - pad.b - ((y - minY) / Math.max(maxY - minY, 1)) * (H - pad.t - pad.b);

  const topNames = new Set([...valid].sort((a, b) => (b.aa_decision_score ?? 0) - (a.aa_decision_score ?? 0)).slice(0, 6).map((r) => r.model));
  const dots = valid.map((r) => {
    const cx = sx(Math.log10(Math.max(0.03, r.latency_ms ?? 1)));
    const cy = sy(r.aa_decision_score ?? 50);
    const col = r.on_prem_phi_safe ? '#22c55e' : '#f97316';
    const lbl = topNames.has(r.model) ? `<text x="${cx + 6}" y="${cy - 5}">${esc(r.model)}</text>` : '';
    return `<circle cx="${cx.toFixed(1)}" cy="${cy.toFixed(1)}" r="4.5" fill="${col}" fill-opacity="0.88"><title>${esc(r.model)}: AA=${fmt(r.aa_decision_score, 2)}, Latency=${fmt(r.latency_ms, 2)}ms, AUROC=${fmt(r.auroc, 4)}</title></circle>${lbl}`;
  }).join('');

  return `
    <div class="card" style="margin-top:12px;">
      <div class="card-title">Pareto Frontier: Inference Latency (log10 ms) vs. AA Decision Score (Green = On-Prem PHI-Safe, Orange = External)</div>
      <div style="overflow-x:auto;">
        <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:260px;min-width:480px;">
          <line x1="${pad.l}" y1="${H - pad.b}" x2="${W - pad.r}" y2="${H - pad.b}" stroke="#475569"/>
          <line x1="${pad.l}" y1="${pad.t}" x2="${pad.l}" y2="${H - pad.b}" stroke="#475569"/>
          <text x="${W / 2}" y="${H - 8}" text-anchor="middle">log10(Latency ms / patient)</text>
          <text x="14" y="${H / 2}" text-anchor="middle" transform="rotate(-90 14 ${H / 2})">AA Decision Score</text>
          <text x="${pad.l}" y="${pad.t + 8}">${fmt(maxY, 1)}</text>
          <text x="${pad.l}" y="${H - pad.b - 4}">${fmt(minY, 1)}</text>
          ${dots}
        </svg>
      </div>
    </div>
  `;
}

function renderLeaderboard(): string {
  if (!state) return '';
  const paradigms = ['ALL', ...Array.from(new Set(state.leaderboard.map((r) => r.paradigm))).sort()];
  const rows = state.leaderboard.filter((r) => {
    if (filterParadigm !== 'ALL' && r.paradigm !== filterParadigm) return false;
    if (filterPhiOnly && !r.on_prem_phi_safe) return false;
    if (filterText && !`${r.model} ${r.paradigm} ${r.mode}`.toLowerCase().includes(filterText.toLowerCase())) return false;
    return true;
  }).sort((a: any, b: any) => {
    const va = a[sortKey] ?? -1e9;
    const vb = b[sortKey] ?? -1e9;
    if (typeof va === 'string' && typeof vb === 'string') return sortDesc ? vb.localeCompare(va) : va.localeCompare(vb);
    return sortDesc ? Number(vb) - Number(va) : Number(va) - Number(vb);
  });

  const cols: Array<[string, string]> = [
    ['model', 'Model'], ['paradigm', 'Paradigm'], ['mode', 'Mode'], ['on_prem_phi_safe', 'PHI-Safe'],
    ['auroc', 'AUROC'], ['pr_auc', 'PR-AUC'], ['brier_cal', 'Brier Cal'], ['ece_cal', 'ECE Cal'],
    ['aa_decision_score', 'AA Score'], ['mae_all', 'MAE All'], ['mae_surge_d10', 'Surge D10 MAE'], ['latency_ms', 'Latency (ms)'],
  ];

  return `
    <div class="card" style="margin-top:12px;">
      <div class="controls" style="justify-content:space-between;">
        <div class="controls">
          <input id="lb-search" type="text" placeholder="Filter models..." value="${esc(filterText)}" />
          <select id="lb-paradigm">${paradigms.map((p) => `<option value="${esc(p)}" ${p === filterParadigm ? 'selected' : ''}>${esc(p)}</option>`).join('')}</select>
          <label style="display:flex;align-items:center;gap:5px;font-size:12px;">
            <input id="lb-phi" type="checkbox" ${filterPhiOnly ? 'checked' : ''} /> On-Prem PHI-Safe Only
          </label>
        </div>
        <span class="kpi-note">Showing ${rows.length} of ${state.leaderboard.length} models (click headers to sort)</span>
      </div>
    </div>
    ${renderParetoSvg(rows)}
    <div class="tbl-wrap" style="margin-top:12px;">
      <table>
        <thead><tr>${cols.map(([k, lbl]) => `<th data-sort="${k}">${esc(lbl)}${sortKey === k ? (sortDesc ? ' ▼' : ' ▲') : ''}</th>`).join('')}</tr></thead>
        <tbody>
          ${rows.map((r) => `
            <tr>
              <td><strong>${esc(r.model)}</strong></td>
              <td>${esc(r.paradigm)}</td>
              <td><span class="${pillClass(r.mode)}">${esc(r.mode)}</span></td>
              <td><span class="${pillClass(r.on_prem_phi_safe)}">${r.on_prem_phi_safe ? 'Yes' : 'No'}</span></td>
              <td>${fmt(r.auroc, 4)}</td>
              <td>${fmt(r.pr_auc, 4)}</td>
              <td>${fmt(r.brier_cal, 4)}</td>
              <td>${fmt(r.ece_cal, 4)}</td>
              <td><strong>${fmt(r.aa_decision_score, 2)}</strong></td>
              <td>${fmt(r.mae_all, 1)}</td>
              <td>${fmt(r.mae_surge_d10, 1)}</td>
              <td>${fmt(r.latency_ms, 2)}</td>
            </tr>
          `).join('')}
        </tbody>
      </table>
    </div>
  `;
}

function renderOllama(): string {
  const ol = state?.live_ollama;
  if (!ol) return '<div class="card" style="margin-top:12px;">No live Ollama evaluation found in artifacts/live_ollama_ed_eval/.</div>';
  const nh = ol.nhamcs_head_to_head || [];
  const mm = ol.mimic_head_to_head || [];
  const sym = ol.live_symmetry_audits || {};
  const delongNh = (ol.delong_tests || {}).nhamcs_2022 || {};

  const symRows = [...(sym.nhamcs_2022_n12 || []), ...(sym.mimic_demo_n10 || [])];

  return `
    <div class="card" style="margin-top:12px;">
      <div class="card-title">Live Local Ollama vs. Trained GBDT Baselines — CDC NHAMCS 2022 Stratified Unseen Hospitals (n=${ol.nhamcs_counts?.medgemma ?? 100})</div>
      <div class="tbl-wrap">
        <table>
          <thead><tr><th>Model</th><th>Mode</th><th>AUROC</th><th>PR-AUC</th><th>Brier</th><th>AA Score</th><th>All-Pass</th><th>MAE (m)</th><th>Mean CPU Latency</th></tr></thead>
          <tbody>
            ${nh.map((r: any) => `
              <tr>
                <td><strong>${esc(r.model)}</strong></td>
                <td><span class="${pillClass(r.mode)}">${esc(r.mode)}</span></td>
                <td>${fmt(r.auroc, 4)}</td>
                <td>${fmt(r.pr_auc, 4)}</td>
                <td>${fmt(r.brier, 4)}</td>
                <td>${fmt(r.aa_decision_score, 2)}</td>
                <td>${fmt(r.all_pass_visit_acc, 4)}</td>
                <td>${fmt(r.mae_los_min, 1)}</td>
                <td>${r.mean_latency_ms ? `${fmt(r.mean_latency_ms, 0)} ms` : '—'}</td>
              </tr>
            `).join('')}
          </tbody>
        </table>
      </div>
    </div>

    <div class="grid g2">
      <div class="card">
        <div class="card-title">Live AA-Symmetry Audit (Real Autoregressive Failure Modes)</div>
        ${symRows.map((s: any, idx: number) => `
          <div style="margin-bottom:10px;padding-bottom:8px;border-bottom:1px solid var(--color-border-secondary, #273449);">
            <div style="display:flex;justify-content:space-between;">
              <strong>${esc(s.model_id)} (${idx < 2 ? 'NHAMCS n=12' : 'MIMIC n=10'})</strong>
              <span class="pill warn">AA-Symmetry: ${fmt(s.aa_symmetry_score_0_100, 2)}/100</span>
            </div>
            <div class="kpi-note">Negation Flip: ${fmt(s.noul_negation_flip_rate * 100, 1)}% | Choice Reversal: ${fmt(s.choice_reversal_flip_rate * 100, 1)}% | Key Shuffle: ${fmt(s.json_key_shuffle_flip_rate * 100, 1)}% | Max Batch Drift: ${fmt(s.max_cross_question_batch_drift, 3)}</div>
            <div class="bar-bg" style="margin-top:4px;"><div class="bar-fill" style="width:${Math.min(100, s.aa_symmetry_score_0_100)}%;background:${s.aa_symmetry_score_0_100 > 70 ? '#22c55e' : '#f59e0b'};"></div></div>
          </div>
        `).join('')}
      </div>
      <div class="card">
        <div class="card-title">Sun & Xu DeLong Tests (NHAMCS n=100) + MIMIC-IV-ED Demo (n=41)</div>
        <div class="tbl-wrap" style="margin-bottom:10px;">
          <table>
            <thead><tr><th>Live Model vs Baseline</th><th>Delta AUC</th><th>z-stat</th><th>p-value</th></tr></thead>
            <tbody>
              ${Object.entries(delongNh).flatMap(([m, comps]: [string, any]) =>
                Object.entries(comps).map(([b, d]: [string, any]) => `<tr><td>${esc(m)} ${esc(b)}</td><td>${fmt(d.diff_b_minus_a, 4)}</td><td>${fmt(d.z_stat, 2)}</td><td>${fmt(d.p_value, 4)}</td></tr>`)
              ).join('')}
            </tbody>
          </table>
        </div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>MIMIC-Demo Model</th><th>AUROC</th><th>Brier</th><th>AA Score</th><th>MAE (m)</th></tr></thead>
            <tbody>
              ${mm.map((r: any) => `<tr><td>${esc(r.model)}</td><td>${fmt(r.auroc, 4)}</td><td>${fmt(r.brier, 4)}</td><td>${fmt(r.aa_decision_score, 2)}</td><td>${fmt(r.mae_los_min, 1)}</td></tr>`).join('')}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  `;
}

function renderSandbox(): string {
  const sim = simWhatIfRes;
  const sc = liveScoreRes;
  const hourly: Array<Record<string, any>> = sim?.hourly_series || [];
  let simSvg = '';
  if (hourly.length) {
    const W = 560, H = 160, pad = 28;
    const maxW = Math.max(10, ...hourly.map((h) => Number(h.mean_wait_min || 0)));
    const pts = hourly.map((h, i) => {
      const x = pad + (i / Math.max(1, hourly.length - 1)) * (W - 2 * pad);
      const y = H - pad - (Number(h.mean_wait_min || 0) / maxW) * (H - 2 * pad);
      return `${x.toFixed(1)},${y.toFixed(1)}`;
    }).join(' ');
    simSvg = `
      <svg viewBox="0 0 ${W} ${H}" style="width:100%;max-height:170px;margin-top:8px;">
        <polyline fill="none" stroke="#38bdf8" stroke-width="2" points="${pts}" />
        <text x="${pad}" y="14">Peak Wait: ${fmt(maxW, 1)} min (${hourly.length}h SimPy Replay)</text>
      </svg>
    `;
  }

  return `
    <div class="grid g2">
      <div class="card">
        <div class="card-title">Real-Time Triage Scorer (Calls app_score_live_patient on MCP Server)</div>
        <div class="form-grid">
          <div class="field"><label>Chief Complaint</label><input id="f-cc" value="Chest pain, shortness of breath" /></div>
          <div class="field"><label>ESI Acuity (1-5)</label><select id="f-ac">${[1,2,3,4,5].map((n) => `<option value="${n}" ${n === 2 ? 'selected' : ''}>${n}</option>`).join('')}</select></div>
          <div class="field"><label>Transport</label><select id="f-tr"><option value="AMBULANCE" selected>AMBULANCE</option><option value="WALK IN">WALK IN</option></select></div>
          <div class="field"><label>Heart Rate (bpm)</label><input id="f-hr" type="number" value="112" /></div>
          <div class="field"><label>Systolic BP</label><input id="f-sbp" type="number" value="106" /></div>
          <div class="field"><label>SpO2 (%)</label><input id="f-o2" type="number" value="94" /></div>
          <div class="field"><label>Queue Length t0</label><input id="f-q" type="number" value="6" /></div>
          <div class="field"><label>Decision Model</label>
            <select id="f-model">
              <option value="ollama-medgemma-4b" selected>Ollama_MedGemma_4B (Live On-Prem)</option>
              <option value="ollama-slmjev-1.7b">Ollama_SLMJev_1.7B (Live On-Prem)</option>
              <option value="ollama-qwen25-1.5b">Ollama_Qwen2.5_1.5B (Live On-Prem)</option>
              <option value="openjev-qwen3-4b">OpenJev_Qwen3_4B_Pointer</option>
              <option value="liquid-d1.2-ultra">Liquid_d1_2_Ultra</option>
              <option value="verdict-1.4-151m">Verdict_1.4_151M_CPU</option>
            </select>
          </div>
          <div class="field"><label>Execution Mode</label>
            <select id="f-mode"><option value="live" selected>live (Ollama)</option><option value="mock">mock (Fast Heuristic)</option></select>
          </div>
        </div>
        <div style="margin-top:10px;display:flex;gap:8px;align-items:center;">
          <button id="btn-score" type="button" class="primary" ${liveScoreBusy ? 'disabled' : ''}>${liveScoreBusy ? 'Scoring on MCP Server...' : 'Score Patient Live'}</button>
          <span class="kpi-note">${esc(liveScoreErr)}</span>
        </div>
        ${sc ? `
          <div style="margin-top:12px;padding-top:10px;border-top:1px solid var(--color-border-primary,#334155);">
            <div style="display:flex;justify-content:space-between;align-items:center;">
              <strong>Result (${esc(sc.model_id)} | ${esc(sc.mode)} | ${fmt(sc.latency_ms, 1)} ms)</strong>
              <span class="${pillClass(sc.routing_decision)}">${esc(sc.routing_decision)}</span>
            </div>
            <div class="grid g4" style="margin-top:8px;">
              <div><div class="kpi-note">P(>4h Stay)</div><div class="kpi-val">${fmt((sc.p_exceeds_4hr ?? 0) * 100, 1)}%</div></div>
              <div><div class="kpi-note">P(ED Meds)</div><div class="kpi-val">${fmt((sc.p_requires_med ?? 0) * 100, 1)}%</div></div>
              <div><div class="kpi-note">Est. LOS</div><div class="kpi-val">${fmt(sc.los_estimate_min, 0)}m</div></div>
              <div><div class="kpi-note">Top Dispo</div><div class="kpi-val" style="font-size:16px;">${esc(sc.top_disposition)}</div></div>
            </div>
            <div style="margin-top:8px;">
              ${Object.entries(sc.disposition_probabilities || {}).map(([k, v]: [string, any]) => `
                <div style="display:grid;grid-template-columns:130px 1fr 48px;align-items:center;gap:8px;margin-top:4px;font-size:11px;">
                  <span>${esc(k)}</span>
                  <div class="bar-bg"><div class="bar-fill" style="width:${Math.min(100, Number(v) * 100)}%;"></div></div>
                  <span>${fmt(Number(v) * 100, 1)}%</span>
                </div>
              `).join('')}
            </div>
          </div>
        ` : ''}
      </div>

      <div class="card">
        <div class="card-title">Live SimPy Digital Twin What-If (Calls app_run_live_simpy_whatif)</div>
        <div class="form-grid">
          <div class="field"><label>Main ED Beds: <span id="lbl-beds">51</span></label><input id="s-beds" type="range" min="24" max="80" value="51" /></div>
          <div class="field"><label>Fast-Track Beds: <span id="lbl-ft">4</span></label><input id="s-ft" type="range" min="0" max="12" value="4" /></div>
          <div class="field"><label>Surge Multiplier: <span id="lbl-surge">1.60</span>x</label><input id="s-surge" type="range" min="1.0" max="2.2" step="0.1" value="1.6" /></div>
        </div>
        <div style="margin-top:10px;display:flex;gap:8px;align-items:center;">
          <button id="btn-sim" type="button" class="primary" ${simWhatIfBusy ? 'disabled' : ''}>${simWhatIfBusy ? 'Running 168h SimPy...' : 'Run Live SimPy Replay'}</button>
          <span class="kpi-note">${esc(simWhatIfErr)}</span>
        </div>
        ${sim ? `
          <div class="grid g4" style="margin-top:10px;">
            <div><div class="kpi-note">Mean Wait</div><div class="kpi-val">${fmt(sim.mean_wait_min, 1)}m</div></div>
            <div><div class="kpi-note">P90 Wait</div><div class="kpi-val">${fmt(sim.p90_wait_min, 1)}m</div></div>
            <div><div class="kpi-note">LWBS Rate</div><div class="kpi-val">${fmt((sim.lwbs_rate ?? 0) * 100, 2)}%</div></div>
            <div><div class="kpi-note">&gt;4h Stay</div><div class="kpi-val">${fmt((sim.exceeds_4hr_rate ?? 0) * 100, 1)}%</div></div>
          </div>
          ${simSvg}
        ` : ''}
      </div>
    </div>
  `;
}

function renderWaittimeAndPlots(): string {
  if (!state) return '';
  const wtRows = (state.waittime?.leaderboard || []).slice().sort((a: any, b: any) => b.auroc_wait_gt_60m - a.auroc_wait_gt_60m);
  const fair = (state.subgroup_fairness || []).slice(0, 20);
  const plots = plotsCache[state.active_run] || [];

  return `
    <div class="grid g2">
      <div class="card">
        <div class="card-title">Real Observed US ED WAITTIME (&gt;60m Wait, n=13,083, Test n=1,334)</div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Model</th><th>AUROC</th><th>PR-AUC</th><th>Brier Cal</th><th>ECE</th><th>Wait MAE</th><th>RMSE</th></tr></thead>
            <tbody>
              ${wtRows.map((r: any) => `
                <tr><td><strong>${esc(r.model)}</strong></td><td>${fmt(r.auroc_wait_gt_60m, 4)}</td><td>${fmt(r.pr_auc_wait_gt_60m, 4)}</td><td>${fmt(r.brier_cal, 4)}</td><td>${fmt(r.ece_15bin_cal, 4)}</td><td>${fmt(r.mae_wait_min, 2)}m</td><td>${fmt(r.rmse_wait_min, 2)}m</td></tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      </div>
      <div class="card">
        <div class="card-title">Subgroup Fairness (Active Run Sample)</div>
        <div class="tbl-wrap">
          <table>
            <thead><tr><th>Model</th><th>Axis</th><th>Subgroup</th><th>n</th><th>AUROC</th><th>AA Score</th><th>FNR &gt;4h</th></tr></thead>
            <tbody>
              ${fair.map((f: any) => `
                <tr><td>${esc(f.model)}</td><td>${esc(f.axis)}</td><td>${esc(f.subgroup)}</td><td>${f.n}</td><td>${fmt(f.auroc, 3)}</td><td>${fmt(f.aa_decision_score, 1)}</td><td>${fmt(f.fnr_gt4h, 3)}</td></tr>
              `).join('')}
            </tbody>
          </table>
        </div>
      </div>
    </div>

    <div class="card" style="margin-top:12px;">
      <div style="display:flex;justify-content:space-between;align-items:center;">
        <div class="card-title" style="margin:0;">TRIPOD+AI Diagnostic Figures (${esc(state.active_run)})</div>
        <button id="btn-plots" type="button" class="primary" ${plotsBusy ? 'disabled' : ''}>${plotsBusy ? 'Loading PNG Plots...' : (plots.length ? 'Reload 4 PNG Plots' : 'Load Live PNG Plots')}</button>
      </div>
      ${plots.length ? `<div class="img-grid">${plots.map((p) => `<div><div class="kpi-note" style="margin-bottom:4px;">${esc(p.title)}</div><img src="${p.data_uri}" alt="${esc(p.title)}" /></div>`).join('')}</div>` : '<div class="status-line">Click "Load Live PNG Plots" to stream high-resolution diagnostic curves from the MCP server.</div>'}
    </div>
  `;
}

function wireEvents(): void {
  if (activeTab === 'leaderboard') {
    document.getElementById('lb-search')?.addEventListener('input', (e) => {
      filterText = (e.target as HTMLInputElement).value;
      renderAll();
    });
    document.getElementById('lb-paradigm')?.addEventListener('change', (e) => {
      filterParadigm = (e.target as HTMLSelectElement).value;
      renderAll();
    });
    document.getElementById('lb-phi')?.addEventListener('change', (e) => {
      filterPhiOnly = (e.target as HTMLInputElement).checked;
      renderAll();
    });
    document.querySelectorAll('th[data-sort]').forEach((th) => {
      th.addEventListener('click', () => {
        const k = (th as HTMLElement).dataset.sort || 'auroc';
        if (sortKey === k) sortDesc = !sortDesc;
        else { sortKey = k; sortDesc = true; }
        renderAll();
      });
    });
  }

  if (activeTab === 'sandbox') {
    const syncSlider = (id: string, lbl: string, dec = 0) => {
      const inp = document.getElementById(id) as HTMLInputElement | null;
      const out = document.getElementById(lbl);
      if (inp && out) inp.addEventListener('input', () => { out.textContent = dec ? Number(inp.value).toFixed(dec) : inp.value; });
    };
    syncSlider('s-beds', 'lbl-beds');
    syncSlider('s-ft', 'lbl-ft');
    syncSlider('s-surge', 'lbl-surge', 2);

    document.getElementById('btn-score')?.addEventListener('click', async () => {
      liveScoreBusy = true; liveScoreErr = ''; renderAll();
      try {
        const visit = {
          chiefcomplaint: (document.getElementById('f-cc') as HTMLInputElement).value,
          arrival_transport: (document.getElementById('f-tr') as HTMLSelectElement).value,
          acuity: Number((document.getElementById('f-ac') as HTMLSelectElement).value),
          heartrate: Number((document.getElementById('f-hr') as HTMLInputElement).value),
          sbp: Number((document.getElementById('f-sbp') as HTMLInputElement).value),
          o2sat: Number((document.getElementById('f-o2') as HTMLInputElement).value),
          temperature_f: 98.6, resprate: 20, dbp: 72, pain_numeric: 7, arrival_hour: 15, arrival_dow: 2,
          queue_length_t0: Number((document.getElementById('f-q') as HTMLInputElement).value),
        };
        const model_id = (document.getElementById('f-model') as HTMLSelectElement).value;
        const mode = (document.getElementById('f-mode') as HTMLSelectElement).value;
        const res = await app.callServerTool({ name: 'app_score_live_patient', arguments: { visit, model_id, mode } });
        liveScoreRes = (res.structuredContent as Record<string, any>) || null;
      } catch (err: any) {
        liveScoreErr = String(err?.message || err);
      } finally {
        liveScoreBusy = false; renderAll();
      }
    });

    document.getElementById('btn-sim')?.addEventListener('click', async () => {
      simWhatIfBusy = true; simWhatIfErr = ''; renderAll();
      try {
        const res = await app.callServerTool({
          name: 'app_run_live_simpy_whatif',
          arguments: {
            run_id: state?.active_run || 'nhamcs_2022_calibrated_run',
            n_ed_beds: Number((document.getElementById('s-beds') as HTMLInputElement).value),
            n_fast_track_beds: Number((document.getElementById('s-ft') as HTMLInputElement).value),
            surge_multiplier: Number((document.getElementById('s-surge') as HTMLInputElement).value),
          },
        });
        simWhatIfRes = (res.structuredContent as Record<string, any>) || null;
      } catch (err: any) {
        simWhatIfErr = String(err?.message || err);
      } finally {
        simWhatIfBusy = false; renderAll();
      }
    });
  }

  if (activeTab === 'waittime') {
    document.getElementById('btn-plots')?.addEventListener('click', async () => {
      if (!state) return;
      plotsBusy = true; renderAll();
      try {
        const res = await app.callServerTool({ name: 'app_get_diagnostic_plots', arguments: { run_id: state.active_run } });
        const sc = (res.structuredContent as Record<string, any>) || {};
        plotsCache[state.active_run] = sc.plots || [];
      } finally {
        plotsBusy = false; renderAll();
      }
    });
  }
}

function renderAll(): void {
  updateHeader();
  renderTabs();
  const view = document.getElementById('view');
  if (!view) return;
  if (activeTab === 'overview') view.innerHTML = renderOverview();
  else if (activeTab === 'leaderboard') view.innerHTML = renderLeaderboard();
  else if (activeTab === 'ollama') view.innerHTML = renderOllama();
  else if (activeTab === 'sandbox') view.innerHTML = renderSandbox();
  else view.innerHTML = renderWaittimeAndPlots();
  wireEvents();
}

async function loadRun(runId: string): Promise<void> {
  const res = await app.callServerTool({ name: 'app_load_benchmark_run', arguments: { run_id: runId } });
  if (res.structuredContent) {
    state = res.structuredContent as unknown as BenchmarkPayload;
    renderAll();
  }
}

// Register handlers BEFORE app.connect() per SEP-1865 lifecycle rules
app.ontoolinput = () => {
  const meta = document.getElementById('meta-line');
  if (meta) meta.textContent = 'Loading ED Flow benchmark artifacts...';
};

app.ontoolresult = (result) => {
  if (result?.structuredContent) {
    state = result.structuredContent as unknown as BenchmarkPayload;
    renderAll();
  }
};

app.onhostcontextchanged = (ctx) => {
  if (ctx.theme) applyDocumentTheme(ctx.theme);
  if (ctx.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
};

async function boot(): Promise<void> {
  await app.connect();
  const ctx = app.getHostContext();
  if (ctx?.theme) applyDocumentTheme(ctx.theme);
  if (ctx?.styles?.variables) applyHostStyleVariables(ctx.styles.variables);
  syncCapabilities();

  document.getElementById('run-select')?.addEventListener('change', (e) => {
    void loadRun((e.target as HTMLSelectElement).value);
  });
  document.getElementById('btn-refresh')?.addEventListener('click', () => {
    void loadRun(state?.active_run || 'nhamcs_2022_calibrated_run');
  });
  document.getElementById('btn-context')?.addEventListener('click', async () => {
    if (!state) return;
    const top = [...state.leaderboard].sort((a, b) => (b.auroc ?? 0) - (a.auroc ?? 0))[0];
    await app.updateModelContext({
      content: [{
        type: 'text',
        text: `Active ED Benchmark Run: ${state.active_run} (n_test=${state.cohort_summary.n_test}, top AUROC=${fmt(top?.auroc, 4)} by ${top?.model}, AA=${fmt(top?.aa_decision_score, 2)}).`,
      }],
    });
  });
  document.getElementById('btn-chat')?.addEventListener('click', async () => {
    if (!state) return;
    const top = [...state.leaderboard].sort((a, b) => (b.auroc ?? 0) - (a.auroc ?? 0))[0];
    await app.sendMessage({
      role: 'user',
      content: [{
        type: 'text',
        text: `Reviewing ${state.active_run}: Top AUROC is ${fmt(top?.auroc, 4)} (${top?.model}, AA Score ${fmt(top?.aa_decision_score, 2)}). What operational follow-up should we run next?`,
      }],
    });
  });

  if (!state) {
    await loadRun('nhamcs_2022_calibrated_run');
  }
}

void boot();
