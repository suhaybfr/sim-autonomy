// The demo page: turns each step of the car's log into plain language. All numbers come from the running loop.
const $ = id => document.getElementById(id);
const send = order => fetch('/control', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(order) });
let runId = null, rows = [], lane = null, scale = { kmh: 120, ay_max: 0.8 }, isDriver = false;
const kmh = v => Math.round(v * scale.kmh);
const MOVING = 0.03;                                          // m/s

// ---- what is the car doing, and why?  [look, headline, reason]
function explain(r) {
  const limit = Math.round(r.latched_limit), asked = isDriver ? `You ask for ${Math.round(r.user_units)}. ` : '';
  const ran = rows.find(row => row.crossed_red && row.reg_mode !== 'red' && r.t - row.t < 5);
  if (ran) return ['stop', 'Mistake: it ran a red light', 'It did not recognise that light in time. This is what still needs work.'];
  if (r.watchdog) return ['stop', 'Lost sight of the road', 'No camera data for 0.3 seconds, so it cut the motors rather than drive blind.'];
  if (r.reg_mode === 'red') return r.v_act > MOVING ? ['stop', 'Red light ahead: braking', asked + 'It is easing to a stop at the line.']
                                                    : ['stop', 'Waiting at the red light', asked + 'It will not move until the light is green.'];
  if (r.reg_mode === 'stop') return r.v_act > MOVING ? ['stop', 'Stop sign ahead: braking', asked + 'It is easing to a stop at the line.']
                                                     : ['stop', 'Stopped at the stop sign', 'It waits two seconds, then moves on.'];
  if (r.active === 'curvature') return ['slow', 'Sharp bend: slowing down', asked + 'Any faster would push it sideways out of the lane.'];
  if (r.active === 'sign' && r.v_sign < 0.999) return r.v_sign * scale.kmh > limit - 1 && r.v_act <= r.v_sign + 0.02
    ? ['slow', `Holding the ${limit} limit`, asked + 'The sign decides, not the accelerator.']
    : ['slow', 'Lower limit ahead: slowing', asked + 'It will be at the new limit when it reaches the sign.'];
  if (isDriver) return ['', r.user_units ? 'You are in control' : 'Press the accelerator', r.user_units ? 'Your speed is safe here. The car is steering.' : 'The car steers; you choose the speed.'];
  return ['', 'Road is clear', 'Following its lane at a comfortable speed.'];
}

function showNow(r) {
  const [look, what, why] = explain(r);
  document.querySelector('.dash').className = `dash ${look}`;
  $('what').textContent = what; $('why').textContent = why;
  $('speed').textContent = kmh(r.v_act);
  const known = r.latched_limit < 120;
  $('limit').textContent = known ? Math.round(r.latched_limit) : '–';
  $('limit').classList.toggle('known', known);
  const sawGreen = rows.some((row, i) => i && rows[i - 1].reg_mode === 'red' && row.reg_mode !== 'red' && r.t - row.t < 3);
  $('light').className = `light ${r.reg_mode === 'red' ? 'red' : sawGreen ? 'green' : ''}`;
}

// ---- tally, driver controls, real-world cards
const IMPACT = [['red', 'Red lights obeyed'], ['stop', 'Stop signs obeyed'], ['limit', 'Slowed for a limit'], ['bend', 'Slowed for a bend'], ['link', 'Safe stops after losing the camera']];
function showImpact(n) {
  const items = IMPACT.map(([key, label]) => [label, n[key]]);
  if (isDriver) items.push(['Time it overruled you', `${n.held_back_s.toFixed(0)} s`]);
  $('impact').innerHTML = items.map(([label, value]) => `<li><span>${label}</span><b>${value}</b></li>`).join('')
    + `<li class="${n.ran_red ? 'bad' : ''}"><span>Red lights it missed</span><b>${n.ran_red}</b></li>`
    + `<li class="${n.lane ? 'bad' : ''}"><span>Times it left its lane</span><b>${n.lane}</b></li>`;
}

function showDriver(r, units) {
  if (document.activeElement !== $('throttle')) $('throttle').value = units;
  $('asked').textContent = Math.round(units);
  $('allowed').textContent = Math.min(Math.round(units), kmh(Math.max(0, r.v_cmd)));
  $('allowed-box').classList.toggle('overruled', !!r.capped);
}

const USES = [
  ['Speed assistance', 'Reads the limit and holds the car to it. Useful for cars, trucks and school buses.', r => r.active === 'sign' && r.reg_mode === 'normal' && r.v_sign < 0.999],
  ['Red light and stop sign braking', 'Stops at the line even with a foot on the accelerator. Made for junctions.', r => r.reg_mode !== 'normal'],
  ['Lane keeping', 'Steers from the camera alone. Useful for highway driving and warehouse vehicles.', r => !r.watchdog && r.v_act > MOVING],
  ['Bend speed control', 'Slows before a sharp curve. Useful on ghat roads and exit ramps.', r => r.active === 'curvature'],
  ['Fail-safe stop', 'If the camera or link dies, the motors stop. Needed in anything that moves by itself.', r => r.watchdog],
];
$('uses').innerHTML = USES.map(([title, text]) => `<div><b>${title}</b>${text}</div>`).join('');
const showUses = r => [...$('uses').children].forEach((card, i) => card.classList.toggle('on', !!r && !!USES[i][2](r)));

// ---- engineering view (drawn only while it is open)
function showEngineering(r, events) {
  if (!$('engineering').open) return;
  CHARTS.forEach(chart => drawChart(chart, rows));
  drawPath($('path'), r, lane);
  const signed = v => (v >= 0 ? '+' : '') + v.toFixed(2);
  $('numbers').innerHTML = [
    ['Turn rate', `${signed(r.omega_hat)} rad/s`], ['Comfortable speed', `${r.v_nom_hat.toFixed(2)} m/s`],
    ['Road curvature', `${signed(r.kappa_hat)} ± ${r.sigma_kappa.toFixed(2)} /m (true ${signed(r.kappa_true_win)})`],
    ['Sideways acceleration', `${Math.abs(r.a_lat).toFixed(2)} of ${scale.ay_max} m/s²`],
    ['Motor power left / right', `${(100 * r.duty_L).toFixed(0)}% / ${(100 * r.duty_R).toFixed(0)}%`],
    ['Thinking time', `signs ${r.yolo_ms.toFixed(0)} ms, road ${r.cnn_ms.toFixed(0)} ms`],
  ].map(([name, value]) => `<tr><td>${name}</td><td>${value}</td></tr>`).join('');
  $('log').innerHTML = [...events].reverse().map(([t, text]) => `<li>${t.toFixed(1)} s: ${text.replace(/</g, '&lt;')}</li>`).join('');
}
buildCharts($('charts'));

// ---- a new run: reset the page
function newRun(d) {
  runId = d.run; rows = []; isDriver = d.driver; scale = d.scale;
  $('driver').hidden = !isDriver;
  $('try').hidden = !d.switches;
  $('scenarios').innerHTML = d.scenarios.map(s =>
    `<button data-id="${s.id}" aria-pressed="${s.id === d.info.id}"><b>${s.title}</b><span>${s.text}</span></button>`).join('');
}

const STATUS = { ready: 'Ready', running: 'Driving live', finished: 'Trip finished' };
const stream = new EventSource('/stream');
stream.onmessage = message => {
  const d = JSON.parse(message.data);
  if (d.run !== runId) newRun(d);
  $('status').textContent = STATUS[d.status];
  $('status').classList.toggle('live', d.status === 'running');
  $('idle').hidden = d.status !== 'ready';
  $('idle').textContent = d.scenarios?.length === 0 ? 'Starting…' : $('idle').textContent;
  showImpact(d.impact);
  if (d.switches) for (const button of document.querySelectorAll('[data-switch]')) {
    const on = button.dataset.switch === 'link' ? !d.switches.link : d.switches.dusk;
    button.setAttribute('aria-pressed', on);
    button.textContent = button.dataset.switch === 'link' ? (on ? 'Reconnect the camera' : 'Cut the camera link') : (on ? 'Back to daylight' : 'Turn on dusk');
  }
  lane = d.lane;
  if (!d.rows.length) return;
  rows.push(...d.rows);
  const r = rows.at(-1);
  rows = rows.filter(row => row.t > r.t - WINDOW);
  for (const name of ['cam', 'roi', 'map']) if (!$(name).src) $(name).src = `/${name}.mjpg`;
  showNow(r); showUses(d.status === 'running' ? r : null); showEngineering(r, d.events);
  if (isDriver) showDriver(r, d.throttle);
};
stream.onerror = () => { $('status').textContent = 'Not connected'; $('status').classList.remove('live'); };

// ---- buttons and keys
$('scenarios').onclick = e => { const button = e.target.closest('button'); if (button) send({ scenario: button.dataset.id }); };
$('throttle').oninput = e => send({ throttle: +e.target.value });
$('throttle').onchange = e => e.target.blur();
document.querySelectorAll('[data-switch]').forEach(button => button.onclick = () => {
  const on = button.getAttribute('aria-pressed') === 'true';
  send(button.dataset.switch === 'link' ? { link: on } : { dusk: !on });
  button.blur();
});
addEventListener('keydown', e => {
  const key = e.key.toLowerCase();
  if (!isDriver || !['w', 's', ' '].includes(key) || e.target.closest('button, summary')) return;
  e.preventDefault();
  send({ key });
});
