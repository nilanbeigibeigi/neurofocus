// NeuroFocus live demo: EEG simulator + Welch band power + logistic regression, all in the browser.
// The simulator mirrors src/eeg_sim.py and the features mirror src/features.py.
(async function () {
  const M = await (await fetch("model.json")).json();
  const S = M.sim, FS = S.fs, CH = S.channels, BANDS = Object.entries(S.bands);
  const NB = BANDS.length, NC = CH.length;
  const COLORS = { focused: "#1f5c57", relaxed: "#4a7fb5", drowsy: "#b5814a" };
  const SIGNATURE = { focused: "beta", relaxed: "alpha", drowsy: "theta" };

  // ---------- random helpers ----------
  const U = (a, b) => a + Math.random() * (b - a);
  function N(m = 0, s = 1) { let u = 0, v = 0; while (!u) u = Math.random(); while (!v) v = Math.random(); return m + s * Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v); }

  // ---------- simulated person ----------
  let subj, osc, subjCount = 0;
  function newSubject() {
    subjCount++;
    const alphaPeak = U(8.8, 11.5);
    subj = { gain: Math.exp(N(0, 0.2)), bandGain: {}, alphaPeak };
    osc = [];
    for (const [b, [lo, hi]] of BANDS) {
      subj.bandGain[b] = Math.exp(N(0, 0.18));
      for (let k = 0; k < S.n_osc; k++) {
        const f = b === "alpha" ? Math.min(12.9, Math.max(8, alphaPeak + N(0, 0.4))) : U(lo + 0.2, hi - 0.2);
        osc.push({ b, lo, hi, f, phase: U(0, 6.283), drift: 0, sd: S.freq_jitter * (hi - lo), envF: U(0.2, 0.8), envP: U(0, 6.283) });
      }
    }
    document.getElementById("subj").textContent = `· person #${subjCount}, alpha peak ${alphaPeak.toFixed(1)} Hz`;
  }

  // ---------- state + streaming ----------
  let target = "focused", weights = { focused: 1, relaxed: 0, drowsy: 0 }, logI = 0;
  const noise = new Array(NC).fill(0);
  let blinks = [], t = 0;
  const BUF = FS * 6, buf = CH.map(() => new Float32Array(BUF)); let head = 0, total = 0;
  const aDrift = Math.exp(-1 / (0.5 * FS)), aI = Math.exp(-1 / (4 * FS));

  function sample() {
    // glide between states over ~2.5 s so the model has to track a real transition
    for (const s of S.states) weights[s] += ((s === target ? 1 : 0) - weights[s]) * (1 / (2.5 * FS)) * 3;
    logI = aI * logI + N(0, Math.sqrt(1 - aI * aI) * 0.35);
    const inten = Math.exp(logI);
    const out = new Array(NC).fill(0);
    for (const o of osc) {
      o.drift = aDrift * o.drift + N(0, o.sd * Math.sqrt(1 - aDrift * aDrift));
      const fi = Math.min(o.hi, Math.max(o.lo, o.f + o.drift));
      o.phase += 2 * Math.PI * fi / FS;
      const env = 0.65 + 0.35 * Math.sin(2 * Math.PI * o.envF * t + o.envP);
      let amp = 0;
      for (const s of S.states) amp += weights[s] * S.state_amp[s][o.b] * (SIGNATURE[s] === o.b ? inten : 1);
      const v = Math.sin(o.phase) * env * amp * subj.bandGain[o.b] / Math.sqrt(S.n_osc);
      for (let c = 0; c < NC; c++) out[c] += v * S.topo[o.b][c];
    }
    let rate = 0; for (const s of S.states) rate += weights[s] * S.blink_rate[s];
    if (Math.random() < rate / FS) blinks.push(t + 0.25);
    blinks = blinks.filter(b0 => t - b0 < 0.5);
    let bump = 0; for (const b0 of blinks) bump += 110 * Math.exp(-0.5 * ((t - b0) / 0.08) ** 2);
    for (let c = 0; c < NC; c++) {
      noise[c] = 0.95 * noise[c] + N();
      out[c] += S.noise_amp * noise[c] / 3.2 + N(0, 1.5) + S.blink_topo[c] * bump;
      buf[c][head] = out[c] * subj.gain;
    }
    head = (head + 1) % BUF; total++; t += 1 / FS;
  }

  // ---------- features (mirror of src/features.py) ----------
  const NP = 128, STEP = 64, NBIN = NP / 2 + 1;
  const win = Float64Array.from({ length: NP }, (_, i) => 0.5 - 0.5 * Math.cos(2 * Math.PI * i / NP));
  const wss = win.reduce((a, w) => a + w * w, 0), scale = 1 / (FS * wss);
  const COS = [], SIN = [];
  for (let k = 0; k < NBIN; k++) { COS.push(new Float64Array(NP)); SIN.push(new Float64Array(NP)); for (let n = 0; n < NP; n++) { COS[k][n] = Math.cos(2 * Math.PI * k * n / NP); SIN[k][n] = Math.sin(2 * Math.PI * k * n / NP); } }
  function welch(x) {
    const psd = new Float64Array(NBIN); let nseg = 0; const seg = new Float64Array(NP);
    for (let i = 0; i + NP <= x.length; i += STEP) {
      let mean = 0; for (let n = 0; n < NP; n++) mean += x[i + n]; mean /= NP;
      for (let n = 0; n < NP; n++) seg[n] = (x[i + n] - mean) * win[n];
      for (let k = 0; k < NBIN; k++) {
        let re = 0, im = 0; for (let n = 0; n < NP; n++) { re += seg[n] * COS[k][n]; im -= seg[n] * SIN[k][n]; }
        let p = (re * re + im * im) * scale; if (k > 0 && k < NBIN - 1) p *= 2; psd[k] += p;
      }
      nseg++;
    }
    for (let k = 0; k < NBIN; k++) psd[k] /= nseg;
    return psd;
  }
  function lastWindow(c, n) { const x = new Float64Array(n); for (let i = 0; i < n; i++) x[i] = buf[c][(head - n + i + BUF) % BUF]; return x; }
  function features() {
    const df = FS / NP, bp = {}, f = [];
    for (let c = 0; c < NC; c++) {
      const p = welch(lastWindow(c, 2 * FS));
      for (const [b, [lo, hi]] of BANDS) {
        let s = 0; for (let k = 0; k < NBIN; k++) { const fr = k * df; if (fr >= lo && fr < hi) s += p[k]; }
        bp[b + CH[c]] = s * df; f.push(Math.log10(s * df + 1e-9));
      }
    }
    const totOz = BANDS.reduce((a, [b]) => a + bp[b + "Oz"], 0);
    f.push(Math.log10(bp.thetaFz / bp.betaFz));
    f.push(bp.alphaOz / totOz);
    f.push(Math.log10((bp.deltaCz + bp.thetaCz) / (bp.betaCz + bp.gammaCz)));
    return { f, bp };
  }
  function predict(f) {
    const z = f.map((v, i) => (v - M.mean[i]) / M.scale[i]);
    const logits = M.coef.map((w, k) => w.reduce((a, wi, i) => a + wi * z[i], M.intercept[k]));
    const mx = Math.max(...logits), e = logits.map(l => Math.exp(l - mx)), sum = e.reduce((a, b) => a + b);
    const out = {}; M.classes.forEach((c, k) => out[c] = e[k] / sum); return out;
  }

  // ---------- UI ----------
  const $ = id => document.getElementById(id);
  $("acc").textContent = (M.cv["Logistic Regression"].accuracy * 100).toFixed(1) + "%";
  $("probs").innerHTML = S.states.map(s => `<div class="prob"><div class="l"><span>${s}</span><span id="p-${s}">–</span></div><div class="bar"><i id="b-${s}" style="background:${COLORS[s]};width:0"></i></div></div>`).join("");
  const btns = [...document.querySelectorAll(".btn[data-s]")];
  function setTarget(s) { target = s; btns.forEach(b => b.classList.toggle("on", b.dataset.s === s)); $("truth").textContent = s; $("truth").style.color = COLORS[s]; }
  btns.forEach(b => b.onclick = () => { stopTour(); setTarget(b.dataset.s); });
  let tour = null;
  function stopTour() { if (tour) { clearInterval(tour); tour = null; $("tour").classList.remove("on"); } }
  $("tour").onclick = () => {
    if (tour) return stopTour();
    $("tour").classList.add("on"); let i = S.states.indexOf(target);
    tour = setInterval(() => { i = (i + 1) % 3; setTarget(S.states[i]); }, 9000);
  };
  $("newbrain").onclick = () => newSubject();

  function fit(cv) { const r = cv.getBoundingClientRect(), d = devicePixelRatio || 1; cv.width = r.width * d; cv.height = r.height * d; const g = cv.getContext("2d"); g.setTransform(d, 0, 0, d, 0, 0); return [g, r.width, r.height]; }

  function drawEEG() {
    const [g, W, H] = fit($("eeg"));
    const lane = H / NC, left = 34;
    let wsum = 0, col = [0, 0, 0];
    const rgb = { focused: [31, 92, 87], relaxed: [74, 127, 181], drowsy: [181, 129, 74] };
    for (const s of S.states) { wsum += weights[s]; rgb[s].forEach((v, i) => col[i] += v * weights[s]); }
    g.strokeStyle = `rgb(${col.map(v => v / wsum | 0)})`; g.lineWidth = 1.1;
    g.font = "12px Karla, sans-serif"; g.fillStyle = "#66706c";
    for (let c = 0; c < NC; c++) {
      const y0 = lane * (c + 0.5);
      g.fillText(CH[c], 2, y0 + 4);
      g.beginPath();
      for (let i = 0; i < BUF; i++) {
        const v = buf[c][(head + i) % BUF], x = left + (W - left) * i / (BUF - 1), y = y0 - v * lane / 110;
        i ? g.lineTo(x, y) : g.moveTo(x, y);
      }
      g.stroke();
    }
    g.strokeStyle = "#e3e6e4"; g.beginPath();
    for (let s = 0; s <= 6; s++) { const x = left + (W - left) * s / 6; g.moveTo(x, H - 4); g.lineTo(x, H); } g.stroke();
  }

  const hist = []; let agree = 0, judged = 0;
  function drawTimeline() {
    const [g, W, H] = fit($("timeline"));
    const n = 120, pad = 14, h = H - pad;
    g.strokeStyle = "#eef0ef"; g.beginPath(); [0, .5, 1].forEach(v => { g.moveTo(0, h * (1 - v)); g.lineTo(W, h * (1 - v)); }); g.stroke();
    hist.forEach((p, i) => { g.fillStyle = COLORS[p.truth]; g.globalAlpha = .18; g.fillRect(W * (i + n - hist.length) / n, h + 4, W / n + 1, 6); });
    g.globalAlpha = 1;
    for (const s of S.states) {
      g.strokeStyle = COLORS[s]; g.lineWidth = 2; g.beginPath();
      hist.forEach((p, i) => { const x = W * (i + n - hist.length) / n, y = h * (1 - p.prob[s]); i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.stroke();
    }
    g.fillStyle = "#66706c"; g.font = "11px Karla"; g.fillText("100%", 2, 10); g.fillText("−60 s", 2, h - 3); g.fillText("now", W - 22, h - 3);
  }

  function drawBands(bp) {
    const [g, W, H] = fit($("bands"));
    const names = BANDS.map(([b]) => b), vals = names.map(b => Math.log10(CH.reduce((a, c) => a + bp[b + c], 0) / NC));
    const lo = -0.5, hi = 2.6, bw = W / names.length;
    names.forEach((b, i) => {
      const v = Math.max(0, (vals[i] - lo) / (hi - lo)), h = v * (H - 34);
      const sig = Object.entries(SIGNATURE).find(([, x]) => x === b);
      g.fillStyle = sig ? COLORS[sig[0]] : "#9aa39f";
      g.fillRect(i * bw + 8, H - 20 - h, bw - 16, h);
      g.fillStyle = "#1d2321"; g.font = "12px Karla"; g.textAlign = "center";
      g.fillText(b, i * bw + bw / 2, H - 5);
    });
  }

  window.NeuroFocus = { features, predict, setTarget };  // handy for testing in the console
  newSubject(); setTarget("focused");
  for (let i = 0; i < FS * 3; i++) sample();
  let last = performance.now(), sinceFeat = 0;
  function loop(now) {
    let n = Math.min(Math.round((now - last) / 1000 * FS), FS); last += n * 1000 / FS;
    for (let i = 0; i < n; i++) sample();
    sinceFeat += n;
    if (sinceFeat >= FS / 2 && total >= 2 * FS) {
      sinceFeat = 0;
      const { f, bp } = features(), prob = predict(f);
      const best = Object.entries(prob).sort((a, b) => b[1] - a[1])[0][0];
      hist.push({ prob, truth: target }); if (hist.length > 120) hist.shift();
      if (weights[target] > 0.95) { judged++; if (best === target) agree++; }
      $("verdict").textContent = best; $("verdict").style.color = COLORS[best];
      $("conf").textContent = (prob[best] * 100).toFixed(0) + "% sure";
      for (const s of S.states) { $("p-" + s).textContent = (prob[s] * 100).toFixed(0) + "%"; $("b-" + s).style.width = prob[s] * 100 + "%"; }
      $("focusScore").textContent = Math.round(prob.focused * 100) + " / 100";
      $("live").textContent = judged ? (agree / judged * 100).toFixed(0) + "% of " + judged + " reads" : "–";
      drawTimeline(); drawBands(bp);
    }
    drawEEG();
    requestAnimationFrame(loop);
  }
  requestAnimationFrame(loop);
})();
