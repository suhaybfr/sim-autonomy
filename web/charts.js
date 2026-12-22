// The engineering view: rolling charts and the top-down path. Plain canvas, so the demo needs no internet.
const colour = name => getComputedStyle(document.documentElement).getPropertyValue(`--${name}`).trim();
const WINDOW = 20;                                           // seconds shown
const ratio = (a, b) => (b > 0.05 ? a / b : null);

const CHARTS = [
  { title: 'Speed: the smallest limit wins', unit: 'm/s', range: [0, 1.05], lines: [
    ['actual', 'violet', r => r.v_act], ['sign or light allows', 'orange', r => Math.min(r.v_sign, 1.02)],
    ['wanted', 'green', r => r.v_user ?? r.v_nom_hat], ['posted limit (truth)', 'grey', r => r.true_limit]] },
  { title: 'Turn rate', unit: 'rad/s', range: [-1, 1], lines: [
    ['command', 'blue', r => r.omega_cmd], ['CNN raw', 'orange', r => r.omega_hat], ['actual', 'violet', r => r.omega_act]] },
  { title: 'Road curvature', unit: '1/m', range: [-1, 1], lines: [
    ['CNN estimate', 'green', r => r.kappa_hat], ['true road', 'grey', r => r.kappa_true_win], ['driven', 'violet', r => ratio(r.omega_act, r.v_act)]] },
  { title: 'Position in lane', unit: 'cm', range: [-24, 24], lines: [
    ['offset from centre', 'violet', r => 100 * r.e_ct], ['lane edge', 'grey', r => 50 * r.width], ['', 'grey', r => -50 * r.width]] },
];

function sharpContext(canvas) {                              // crisp on high-resolution screens
  const scale = devicePixelRatio || 1, height = canvas.dataset.height ??= canvas.height;
  canvas.width = canvas.clientWidth * scale; canvas.height = height * scale;
  const ctx = canvas.getContext('2d');
  ctx.scale(scale, scale);
  return [ctx, canvas.clientWidth, +height];
}

function buildCharts(host) {
  for (const chart of CHARTS) {
    const figure = document.createElement('figure');
    figure.innerHTML = `<figcaption>${chart.title} <small>${chart.unit}</small></figcaption><canvas height="170"></canvas>
      <div class="legend">${chart.lines.filter(l => l[0]).map(([label, c]) => `<span class="c-${c}">${label}</span>`).join('')}</div>`;
    chart.canvas = figure.querySelector('canvas');
    host.append(figure);
  }
}

function drawChart({ canvas, range, lines }, rows) {
  const [ctx, width, height] = sharpContext(canvas), left = 36, end = rows.at(-1).t;
  const values = lines.flatMap(([, , get]) => rows.map(get)).filter(Number.isFinite);
  const low = Math.min(range[0], ...values), high = Math.max(range[1], ...values);
  const x = t => width - (end - t) / WINDOW * (width - left), y = v => 6 + (high - v) / (high - low) * (height - 12);
  ctx.font = '12px sans-serif'; ctx.fillStyle = colour('soft'); ctx.strokeStyle = colour('line');
  for (const v of [low, (low + high) / 2, high]) {
    ctx.fillText(+v.toFixed(1), 0, Math.min(height - 2, y(v) + 5));
    ctx.beginPath(); ctx.moveTo(left, y(v)); ctx.lineTo(width, y(v)); ctx.stroke();
  }
  ctx.lineWidth = 2;
  for (const [, c, get] of lines) {
    ctx.strokeStyle = colour(c); ctx.beginPath();
    let drawing = false;
    for (const row of rows) {
      const v = get(row);
      if (!Number.isFinite(v)) { drawing = false; continue; }
      drawing ? ctx.lineTo(x(row.t), y(v)) : ctx.moveTo(x(row.t), y(v));
      drawing = true;
    }
    ctx.stroke();
  }
}

// A path of constant curvature k, starting at the car: [metres ahead, metres left]
const arc = (k, length) => Array.from({ length: 30 }, (_, i) => i / 29 * length)
  .map(d => Math.abs(k) < 1e-4 ? [d, 0] : [Math.sin(k * d) / k, (1 - Math.cos(k * d)) / k]);

function drawPath(canvas, row, lane) {
  const [ctx, width, height] = sharpContext(canvas), scale = (height - 30) / 2.1;
  const line = (points, c, thickness, dash = []) => {
    ctx.strokeStyle = colour(c); ctx.lineWidth = thickness; ctx.setLineDash(dash); ctx.beginPath();
    for (const [ahead, side] of points) ctx.lineTo(width / 2 - side * scale, height - 20 - ahead * scale);
    ctx.stroke();
  };
  if (lane) { line(lane.left, 'grey', 2); line(lane.right, 'grey', 2); line(lane.centre, 'grey', 1, [6, 5]); }
  line(arc(row.kappa_hat, 2), 'green', 3, [2, 6]);
  line(arc(row.omega_hat / Math.max(row.v_nom_hat, 0.05), 2), 'blue', 4);
  const driven = ratio(row.omega_act, row.v_act);
  if (driven !== null) line(arc(driven, 1.5), 'violet', 2);
  ctx.setLineDash([]); ctx.fillStyle = colour('ink'); ctx.beginPath();
  ctx.moveTo(width / 2, height - 32); ctx.lineTo(width / 2 - 8, height - 12); ctx.lineTo(width / 2 + 8, height - 12); ctx.fill();
}
