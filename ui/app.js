(function () {
  'use strict';
  var NS = 'http://www.w3.org/2000/svg';
  var THEME_KEY = 'zero-theme';

  function syncTheme() {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    document.getElementById('themeToggle').textContent = cur === 'dark' ? 'LIGHT' : 'DARK';
  }
  document.getElementById('themeToggle').addEventListener('click', function () {
    var cur = document.documentElement.getAttribute('data-theme') || 'light';
    var next = cur === 'dark' ? 'light' : 'dark';
    document.documentElement.setAttribute('data-theme', next);
    try { localStorage.setItem(THEME_KEY, next); } catch (e) {}
    syncTheme();
  });
  syncTheme();

  function el(tag, cls, text) {
    var n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text !== undefined && text !== null) n.textContent = String(text);
    return n;
  }
  function svgEl(parent, tag, attrs, text) {
    var e = document.createElementNS(NS, tag);
    for (var k in attrs) e.setAttribute(k, String(attrs[k]));
    if (text !== undefined) e.textContent = String(text);
    parent.appendChild(e);
    return e;
  }

  function drawBenchChart(cases) {
    var svg = document.getElementById('benchSvg');
    svg.replaceChildren();
    if (!cases.length) {
      svgEl(svg, 'text', { x: 270, y: 130, 'text-anchor': 'middle', fill: 'var(--mute)', 'font-family': 'var(--mono)', 'font-size': 11 }, 'No saved benchmark cases');
      return;
    }
    var W = 540, H = 260, L = 52, R = 16, T = 20, B = 52;
    var maxE = Math.max.apply(null, cases.map(function (c) { return Number(c.localization_error_m) || 0; }).concat([10]));
    for (var g = 0; g <= 4; g++) {
      var v = (maxE * g) / 4;
      var y = T + (H - T - B) * (1 - g / 4);
      svgEl(svg, 'line', { x1: L, x2: W - R, y1: y, y2: y, stroke: 'var(--line)' });
      svgEl(svg, 'text', { x: L - 8, y: y + 4, 'text-anchor': 'end', fill: 'var(--mute)', 'font-family': 'var(--mono)', 'font-size': 10 }, v.toFixed(1) + 'm');
    }
    var step = (W - L - R) / cases.length;
    var bw = Math.max(14, step * 0.55);
    cases.forEach(function (c, i) {
      var err = Number(c.localization_error_m) || 0;
      var x = L + i * step + (step - bw) / 2;
      var h = ((H - T - B) * err) / maxE;
      var y = H - B - h;
      svgEl(svg, 'rect', { x: x, y: y, width: bw, height: Math.max(2, h), fill: c.held_out ? 'var(--ok)' : 'var(--acc)' });
      svgEl(svg, 'text', { x: x + bw / 2, y: y - 5, 'text-anchor': 'middle', fill: 'var(--ink)', 'font-family': 'var(--mono)', 'font-size': 9 }, err.toFixed(1));
      svgEl(svg, 'text', { x: x + bw / 2, y: H - 24, 'text-anchor': 'middle', fill: 'var(--mute)', 'font-family': 'var(--mono)', 'font-size': 9 }, String(c.case || i).slice(0, 12));
      svgEl(svg, 'text', { x: x + bw / 2, y: H - 10, 'text-anchor': 'middle', fill: 'var(--mute)', 'font-family': 'var(--mono)', 'font-size': 9 }, c.snr_db + ' dB');
    });
  }

  function renderCandidatesTable(candidates) {
    var head = document.getElementById('candHead');
    var body = document.getElementById('candBody');
    head.replaceChildren();
    body.replaceChildren();
    if (!candidates || !candidates.length) {
      head.appendChild(el('th', '', 'Candidates'));
      var trE = el('tr');
      trE.appendChild(el('td', 'mono mute', 'No candidates returned.'));
      body.appendChild(trE);
      return;
    }
    var cols = Object.keys(candidates[0]).slice(0, 8);
    cols.forEach(function (c) { head.appendChild(el('th', '', c)); });
    candidates.forEach(function (row) {
      var tr = el('tr');
      cols.forEach(function (c) {
        var val = row[c];
        if (typeof val === 'number') val = Number.isInteger(val) ? String(val) : val.toFixed(4);
        else if (typeof val === 'object' && val !== null) val = JSON.stringify(val);
        tr.appendChild(el('td', 'mono', val == null ? '—' : String(val)));
      });
      body.appendChild(tr);
    });
  }

  function drawWaveform(wave) {
    var svg = document.getElementById('waveSvg');
    svg.replaceChildren();
    svg.style.display = 'block';
    var t = wave.t || [], y = wave.y || [];
    if (!t.length) return;
    var W = 520, H = 150, L = 12, R = 12, T = 12, B = 12;
    var maxT = t[t.length - 1] || 1;
    var maxY = Math.max.apply(null, y.map(Math.abs).concat([0.01]));
    var pts = t.map(function (tv, i) {
      var px = L + (tv / maxT) * (W - L - R);
      var py = T + (0.5 - (y[i] / (2 * maxY))) * (H - T - B);
      return px.toFixed(1) + ',' + py.toFixed(1);
    }).join(' ');
    svgEl(svg, 'line', { x1: L, x2: W - R, y1: H / 2, y2: H / 2, stroke: 'var(--line)' });
    svgEl(svg, 'polyline', { points: pts, fill: 'none', stroke: 'var(--acc)', 'stroke-width': 1.5 });
  }

  async function init() {
    try {
      var res = await fetch('/api/overview');
      var data = await res.json();
      if (!res.ok) throw new Error(data.error || res.status);
      var cases = data.measured_cases || [];
      document.getElementById('kCases').textContent = String(cases.length);
      if (cases.length) {
        var best = Math.min.apply(null, cases.map(function (c) { return Number(c.localization_error_m) || 999999; }));
        document.getElementById('kBestErr').textContent = best.toFixed(2) + ' m';
      }
      var cfgs = data.configs || [];
      document.getElementById('kConfigs').textContent = String(cfgs.length);
      if (cfgs.length) document.getElementById('cfgInput').value = cfgs[0];
      document.getElementById('navStatus').textContent = 'READY · ' + cases.length + ' BENCHMARKS';

      drawBenchChart(cases);
      var tbody = document.getElementById('benchBody');
      tbody.replaceChildren();
      cases.forEach(function (c) {
        var tr = el('tr');
        tr.appendChild(el('td', 'mono', c.case || '—'));
        tr.appendChild(el('td', 'num', String(c.snr_db)));
        tr.appendChild(el('td', 'mono mute', c.held_out ? 'YES' : 'NO'));
        tr.appendChild(el('td', 'num', Number(c.localization_error_m).toFixed(2)));
        tr.appendChild(el('td', 'num', String(c.evaluations || '—')));
        tr.appendChild(el('td', 'num', c.end_to_end_s ? Number(c.end_to_end_s).toFixed(2) : '—'));
        tbody.appendChild(tr);
      });
    } catch (err) {
      document.getElementById('navStatus').textContent = 'ERROR';
      document.getElementById('expStatus').textContent = 'Error: ' + err.message;
    }
  }

  document.getElementById('snrSlider').addEventListener('input', function () {
    document.getElementById('snrVal').textContent = this.value + ' dB';
  });

  document.getElementById('runExpBtn').addEventListener('click', async function () {
    var btn = this;
    var st = document.getElementById('expStatus');
    btn.disabled = true;
    st.textContent = 'Synthesizing audio, extracting ridges, scoring grid...';
    try {
      var res = await fetch('/api/experiment', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          snr_db: Number(document.getElementById('snrSlider').value),
          held_out: document.getElementById('heldOutChk').checked,
        }),
      });
      var data = await res.json();
      if (!res.ok) throw new Error(data.error || res.status);
      var exp = data.experiment || {};
      var errM = exp.localization_error_m != null ? Number(exp.localization_error_m).toFixed(2) + ' m' : '—';
      document.getElementById('kLastErr').textContent = errM;
      document.getElementById('kLastMeta').textContent = 'SNR ' + document.getElementById('snrSlider').value + ' dB · ' + (data.candidates || []).length + ' candidates';
      document.getElementById('expErrBadge').textContent = 'LOCALIZATION ERROR: ' + errM;
      document.getElementById('expDetails').textContent = 'Evaluations: ' + (data.evaluations || '—') + (data.runtime_s ? ' · ' + Number(data.runtime_s).toFixed(2) + 's' : '');
      document.getElementById('expOutput').style.display = 'block';
      var bust = '?t=' + Date.now();
      var audioEl = document.getElementById('expAudio');
      audioEl.style.display = data.has_audio ? 'block' : 'none';
      if (data.has_audio) audioEl.src = '/api/last-audio' + bust;
      var frame = document.getElementById('reportFrame');
      frame.style.display = data.has_report ? 'block' : 'none';
      if (data.has_report) frame.src = '/api/last-report' + bust;
      renderCandidatesTable(data.candidates || []);
      document.getElementById('expJson').textContent = JSON.stringify(exp, null, 2);
      st.textContent = 'Completed.';
    } catch (err) {
      st.textContent = 'Error: ' + err.message;
    } finally {
      btn.disabled = false;
    }
  });

  document.getElementById('annotateBtn').addEventListener('click', async function () {
    var st = document.getElementById('annStatus');
    var fileInput = document.getElementById('audioFile');
    if (!document.getElementById('authChk').checked) {
      st.textContent = 'Confirm authorization checkbox first.';
      return;
    }
    if (!fileInput.files || !fileInput.files.length) {
      st.textContent = 'Select a .wav or .flac file first.';
      return;
    }
    var file = fileInput.files[0];
    st.textContent = 'Analyzing ' + file.name + '...';
    var reader = new FileReader();
    reader.onload = async function () {
      try {
        var b64 = String(reader.result).split(',')[1] || '';
        var res = await fetch('/api/annotate', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            authorized: true,
            filename: file.name,
            audio_base64: b64,
            low_hz: Number(document.getElementById('lowHz').value),
            high_hz: Number(document.getElementById('highHz').value),
          }),
        });
        var data = await res.json();
        if (!res.ok) throw new Error(data.error || res.status);
        drawWaveform(data.waveform || {});
        var out = document.getElementById('annJson');
        out.style.display = 'block';
        out.textContent = JSON.stringify({
          sample_rate: data.sample_rate,
          duration_s: data.duration_s,
          proposals: data.proposals,
          ridge_quality: data.ridge_quality,
          ridge_error: data.ridge_error,
          ridge: data.ridge,
        }, null, 2);
        st.textContent = 'Analyzed ' + file.name + ' (' + data.duration_s + 's @ ' + data.sample_rate + ' Hz).';
      } catch (err) {
        st.textContent = 'Error: ' + err.message;
      }
    };
    reader.readAsDataURL(file);
  });

  document.getElementById('localSearchBtn').addEventListener('click', async function () {
    var st = document.getElementById('localStatus');
    var out = document.getElementById('localJson');
    st.textContent = 'Running local config search...';
    try {
      var res = await fetch('/api/local-search', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ config_path: document.getElementById('cfgInput').value.trim() }),
      });
      var data = await res.json();
      if (!res.ok) throw new Error(data.error || res.status);
      out.style.display = 'block';
      out.textContent = JSON.stringify(data, null, 2);
      st.textContent = 'Search completed (' + (data.candidates || []).length + ' candidates).';
    } catch (err) {
      st.textContent = 'Error: ' + err.message;
    }
  });

  init();
})();
