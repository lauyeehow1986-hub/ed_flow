import { build } from 'esbuild';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const outDir = path.join(__dirname, 'dist');
fs.mkdirSync(outDir, { recursive: true });

const bundled = await build({
  entryPoints: [path.join(__dirname, 'src', 'app.ts')],
  bundle: true,
  minify: true,
  format: 'iife',
  target: ['es2020'],
  write: false,
});

const jsCode = bundled.outputFiles[0].text;
const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>ED Flow Benchmark — Live MCP App</title>
<style>
  *, *::before, *::after { box-sizing: border-box; }
  html, body {
    margin: 0;
    padding: 0;
    background: var(--color-background-primary, #0f172a);
    color: var(--color-text-primary, #f1f5f9);
    font-family: var(--font-sans, system-ui, -apple-system, sans-serif);
    font-size: 13px;
    line-height: 1.45;
  }
  .shell { max-width: 1220px; margin: 0 auto; padding: 14px; }
  .header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 10px; padding-bottom: 12px; border-bottom: 1px solid var(--color-border-primary, #334155);
  }
  .title { font-size: 16px; font-weight: 700; margin: 0; }
  .sub { font-size: 12px; color: var(--color-text-secondary, #94a3b8); margin-top: 2px; }
  .controls { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  select, input, button {
    font-family: inherit; font-size: 12px; border-radius: 6px;
    border: 1px solid var(--color-border-primary, #334155);
    background: var(--color-background-secondary, #1e293b);
    color: var(--color-text-primary, #f1f5f9);
    padding: 6px 10px;
  }
  button { cursor: pointer; font-weight: 600; transition: opacity 0.15s; }
  button:hover { opacity: 0.88; }
  button.primary {
    background: var(--color-background-info, #2563eb);
    color: var(--color-text-inverse, #ffffff);
    border-color: transparent;
  }
  button:disabled { opacity: 0.5; cursor: not-allowed; }
  .tabs {
    display: flex; gap: 6px; overflow-x: auto; padding: 10px 0;
    border-bottom: 1px solid var(--color-border-primary, #334155);
  }
  .tab {
    background: transparent; border: 1px solid transparent; padding: 6px 12px;
    border-radius: 6px; white-space: nowrap; color: var(--color-text-secondary, #94a3b8);
  }
  .tab.active {
    background: var(--color-background-secondary, #1e293b);
    border-color: var(--color-border-primary, #334155);
    color: var(--color-text-primary, #f1f5f9);
  }
  .grid { display: grid; gap: 12px; margin-top: 12px; }
  .g4 { grid-template-columns: repeat(auto-fit, minmax(190px, 1fr)); }
  .g2 { grid-template-columns: repeat(auto-fit, minmax(340px, 1fr)); }
  .card {
    background: var(--color-background-secondary, #1e293b);
    border: 1px solid var(--color-border-primary, #334155);
    border-radius: 8px; padding: 12px; min-width: 0;
  }
  .card-title {
    font-size: 12px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em;
    color: var(--color-text-secondary, #94a3b8); margin-bottom: 8px;
  }
  .kpi-val { font-size: 22px; font-weight: 700; font-variant-numeric: tabular-nums; }
  .kpi-note { font-size: 11px; color: var(--color-text-secondary, #94a3b8); margin-top: 3px; }
  .tbl-wrap { overflow-x: auto; border: 1px solid var(--color-border-primary, #334155); border-radius: 8px; }
  table { width: 100%; border-collapse: collapse; font-size: 12px; font-variant-numeric: tabular-nums; }
  th, td { padding: 7px 9px; text-align: left; border-bottom: 1px solid var(--color-border-secondary, #273449); white-space: nowrap; }
  th {
    background: var(--color-background-tertiary, #172033);
    color: var(--color-text-secondary, #94a3b8); cursor: pointer; user-select: none; font-weight: 600;
  }
  tr:hover td { background: var(--color-background-tertiary, #172033); }
  .pill {
    display: inline-block; padding: 2px 7px; border-radius: 999px; font-size: 11px; font-weight: 600;
    background: var(--color-background-tertiary, #334155);
  }
  .pill.good { background: var(--color-background-success, #14532d); color: var(--color-text-success, #86efac); }
  .pill.warn { background: var(--color-background-warning, #78350f); color: var(--color-text-warning, #fde68a); }
  .pill.bad { background: var(--color-background-danger, #7f1d1d); color: var(--color-text-danger, #fca5a5); }
  .bar-bg { width: 100%; height: 9px; border-radius: 5px; background: var(--color-background-tertiary, #0f172a); overflow: hidden; }
  .bar-fill { height: 100%; border-radius: 5px; background: #3b82f6; }
  .form-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 8px; }
  .field label { display: block; font-size: 11px; color: var(--color-text-secondary, #94a3b8); margin-bottom: 3px; }
  .field input, .field select { width: 100%; }
  .img-grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(420px, 1fr)); gap: 12px; margin-top: 10px; }
  .img-grid img { width: 100%; height: auto; border-radius: 6px; border: 1px solid var(--color-border-primary, #334155); background: #ffffff; }
  .status-line { font-size: 12px; color: var(--color-text-secondary, #94a3b8); margin-top: 6px; }
  .hidden { display: none !important; }
  svg text { fill: var(--color-text-secondary, #94a3b8); font-size: 11px; }
</style>
</head>
<body>
  <div id="root" class="shell">
    <div class="header">
      <div>
        <h1 class="title">ED Flow Benchmark v3.2 — Live Interactive Reviewer</h1>
        <div id="meta-line" class="sub">Connecting to Antigravity MCP App host...</div>
      </div>
      <div class="controls">
        <select id="run-select" title="Select Benchmark Run"></select>
        <button id="btn-refresh" type="button">Reload Run</button>
        <button id="btn-context" type="button" class="hidden">Attach Summary Context</button>
        <button id="btn-chat" type="button" class="primary hidden">Send Finding to Chat</button>
      </div>
    </div>
    <div id="tabs" class="tabs"></div>
    <div id="view"></div>
  </div>
  <script>${jsCode}</script>
</body>
</html>
`;

const outFile = path.join(outDir, 'ed_flow_mcp_app.html');
fs.writeFileSync(outFile, html, 'utf-8');
console.log('Built', outFile, Buffer.byteLength(html, 'utf-8'), 'bytes');
