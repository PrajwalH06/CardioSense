/* ──────────────────────────────────────────
   ECG Animated Strip — draws a looping
   realistic ECG waveform on a <canvas>.
   ────────────────────────────────────────── */
(function () {
  const canvas = document.getElementById('ecgCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  let W, H, x = 0, frame = 0;

  function resize() {
    const rect = canvas.getBoundingClientRect();
    const dpr = window.devicePixelRatio || 1;
    W = rect.width; H = rect.height;
    canvas.width = W * dpr;
    canvas.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener('resize', resize);
  resize();

  /* Build one ECG complex (PQRST) as a path of y-offsets */
  function ecgY(t) {
    // t goes 0→1 for one full beat cycle
    const mid = H * 0.5;
    const amp = H * 0.35;
    if (t < 0.10) return mid; // baseline
    if (t < 0.18) return mid - Math.sin((t - 0.10) / 0.08 * Math.PI) * amp * 0.18; // P wave
    if (t < 0.24) return mid; // PR segment
    if (t < 0.27) return mid + amp * 0.12; // Q
    if (t < 0.32) return mid - amp * 0.95; // R
    if (t < 0.36) return mid + amp * 0.25; // S
    if (t < 0.44) return mid; // ST segment
    if (t < 0.56) return mid - Math.sin((t - 0.44) / 0.12 * Math.PI) * amp * 0.22; // T wave
    return mid; // baseline till next beat
  }

  const SPEED = 1.8; // px per frame
  const BEAT_WIDTH = 220; // px per beat cycle

  function draw() {
    frame++;
    // Fade trail
    ctx.fillStyle = 'rgba(10, 22, 40, 0.12)';
    ctx.fillRect(0, 0, W, H);

    // Draw a few pixels ahead
    const steps = 3;
    for (let i = 0; i < steps; i++) {
      const xPos = x % W;
      const t = (x % BEAT_WIDTH) / BEAT_WIDTH;
      const y = ecgY(t);

      // Glow
      ctx.beginPath();
      ctx.arc(xPos, y, 3, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(56, 189, 248, 0.5)';
      ctx.fill();

      // Main dot
      ctx.beginPath();
      ctx.arc(xPos, y, 1.5, 0, Math.PI * 2);
      ctx.fillStyle = '#38bdf8';
      ctx.fill();

      // Erase ahead
      ctx.clearRect(xPos + 2, 0, 40, H);

      x += SPEED;
    }

    requestAnimationFrame(draw);
  }

  // Initial clear
  ctx.fillStyle = '#0a1628';
  ctx.fillRect(0, 0, W, H);
  draw();
})();
