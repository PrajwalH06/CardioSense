/* ──────────────────────────────────────────
   CardioSense — Main Application Logic
   ────────────────────────────────────────── */
(function () {
  'use strict';

  const API_BASE = ''; // same origin

  /* ── DOM refs ── */
  const form        = document.getElementById('predictionForm');
  const submitBtn   = document.getElementById('submitBtn');
  const btnText     = document.getElementById('btnText');
  const btnSpinner  = document.getElementById('btnSpinner');
  const sampleBtn   = document.getElementById('sampleBtn');
  const resultPanel = document.getElementById('resultPanel');
  const gaugeCanvas = document.getElementById('gaugeCanvas');
  const gaugeValue  = document.getElementById('gaugeValue');
  const riskBadge   = document.getElementById('riskBadge');
  const featuresList= document.getElementById('featuresList');
  const statModelSt = document.getElementById('statModelStatus');
  const statFeatures= document.getElementById('statFeatures');

  /* ── Fetch model info on load ── */
  async function loadModelInfo() {
    try {
      const res = await fetch(API_BASE + '/model_info');
      const data = await res.json();
      if (data.model_loaded) {
        statModelSt.textContent = 'Ready';
        statModelSt.style.color = 'var(--accent-emerald)';
        statFeatures.textContent = data.feature_count || '—';
      } else {
        statModelSt.textContent = 'Not Loaded';
        statModelSt.style.color = 'var(--accent-rose)';
      }
    } catch {
      statModelSt.textContent = 'Offline';
      statModelSt.style.color = 'var(--accent-rose)';
    }
  }
  loadModelInfo();

  /* ── Sample Data ── */
  const SAMPLE = {
    age: 55, anaemia: 0, creatinine_phosphokinase: 580,
    diabetes: 0, ejection_fraction: 38, high_blood_pressure: 1,
    platelets: 265000, serum_creatinine: 1.9, serum_sodium: 130,
    sex: 1, smoking: 1, time: 4
  };

  sampleBtn.addEventListener('click', () => {
    Object.entries(SAMPLE).forEach(([key, val]) => {
      const el = document.getElementById(key);
      if (el) el.value = val;
    });
  });

  /* ── Form Submit ── */
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const features = {};
    const formData = new FormData(form);
    for (const [key, val] of formData.entries()) {
      features[key] = parseFloat(val);
    }

    // Validate
    for (const v of Object.values(features)) {
      if (isNaN(v)) { alert('Please fill all fields with valid numbers.'); return; }
    }

    // Loading state
    submitBtn.disabled = true;
    btnText.textContent = 'Analyzing…';
    btnSpinner.style.display = 'block';

    try {
      const res = await fetch(API_BASE + '/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ features })
      });
      const data = await res.json();

      if (data.success) {
        showResult(data.prediction, features);
      } else {
        alert('Error: ' + (data.error || 'Unknown error'));
      }
    } catch (err) {
      alert('Connection error. Make sure the backend is running.');
    } finally {
      submitBtn.disabled = false;
      btnText.textContent = 'Analyze Risk';
      btnSpinner.style.display = 'none';
    }
  });

  /* ── Show Result ── */
  function showResult(prediction, features) {
    const prob = prediction.risk_probability;
    const pct = Math.round(prob * 100);
    const level = prediction.risk_level; // Low / Medium / High

    // Show panel
    resultPanel.classList.add('visible');
    resultPanel.scrollIntoView({ behavior: 'smooth', block: 'start' });

    // Animate gauge value
    animateGauge(pct, level);

    // Badge
    riskBadge.className = 'risk-level-badge ' + level.toLowerCase();
    riskBadge.innerHTML = '● ' + level + ' Risk';

    // Feature list
    featuresList.innerHTML = '';
    const labels = {
      age: 'Age', anaemia: 'Anaemia', creatinine_phosphokinase: 'CPK Enzyme',
      diabetes: 'Diabetes', ejection_fraction: 'Ejection Fraction',
      high_blood_pressure: 'High BP', platelets: 'Platelets',
      serum_creatinine: 'Serum Creatinine', serum_sodium: 'Serum Sodium',
      sex: 'Sex', smoking: 'Smoking', time: 'Follow-up'
    };
    Object.entries(features).forEach(([k, v]) => {
      const div = document.createElement('div');
      div.className = 'feature-item';
      div.innerHTML = `<span class="fname">${labels[k] || k}</span><span class="fvalue">${v}</span>`;
      featuresList.appendChild(div);
    });
  }

  /* ── Gauge Drawing ── */
  function animateGauge(targetPct, level) {
    const ctx = gaugeCanvas.getContext('2d');
    const size = 200;
    gaugeCanvas.width = size * 2;
    gaugeCanvas.height = size * 2;
    ctx.setTransform(2, 0, 0, 2, 0, 0);
    const cx = size / 2, cy = size / 2, r = 78;
    const startAngle = Math.PI * 0.75;
    const endAngle = Math.PI * 2.25;
    const totalArc = endAngle - startAngle;

    let current = 0;
    const colorMap = {
      low: '#34d399',
      medium: '#fbbf24',
      high: '#fb7185'
    };
    const color = colorMap[level.toLowerCase()] || '#38bdf8';

    function drawFrame() {
      ctx.clearRect(0, 0, size, size);

      // Background arc
      ctx.beginPath();
      ctx.arc(cx, cy, r, startAngle, endAngle);
      ctx.strokeStyle = 'rgba(56,189,248,0.08)';
      ctx.lineWidth = 10;
      ctx.lineCap = 'round';
      ctx.stroke();

      // Progress arc
      const progress = current / 100;
      const progressAngle = startAngle + totalArc * progress;
      ctx.beginPath();
      ctx.arc(cx, cy, r, startAngle, progressAngle);
      ctx.strokeStyle = color;
      ctx.lineWidth = 10;
      ctx.lineCap = 'round';
      ctx.stroke();

      // Glow
      ctx.shadowColor = color;
      ctx.shadowBlur = 15;
      ctx.beginPath();
      ctx.arc(cx, cy, r, progressAngle - 0.05, progressAngle);
      ctx.strokeStyle = color;
      ctx.lineWidth = 10;
      ctx.lineCap = 'round';
      ctx.stroke();
      ctx.shadowBlur = 0;

      gaugeValue.textContent = Math.round(current) + '%';
      gaugeValue.style.color = color;

      if (current < targetPct) {
        current += Math.max(0.5, (targetPct - current) * 0.08);
        if (current > targetPct) current = targetPct;
        requestAnimationFrame(drawFrame);
      }
    }
    drawFrame();
  }

  /* ── Smooth scroll for nav ── */
  document.querySelectorAll('.nav-links a').forEach(link => {
    link.addEventListener('click', (e) => {
      const href = link.getAttribute('href');
      if (href.startsWith('#')) {
        e.preventDefault();
        const target = document.querySelector(href);
        if (target) target.scrollIntoView({ behavior: 'smooth' });
        document.querySelectorAll('.nav-links a').forEach(l => l.classList.remove('active'));
        link.classList.add('active');
      }
    });
  });
})();
