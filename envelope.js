/* Interactive envelope intro, ambient bokeh, light/particle burst, and screen transition. */
(function () {
  "use strict";

  const introScreen = document.getElementById("intro-screen");
  const bouquetScreen = document.getElementById("bouquet-screen");
  const envelopeBtn = document.getElementById("envelope-btn");
  const replayBtn = document.getElementById("replay-btn");
  const bokehCanvas = document.getElementById("intro-bokeh");
  const burstCanvas = document.getElementById("burst-canvas");
  const bouquetCanvas = document.getElementById("bouquet-canvas");
  const orbitHint = document.getElementById("orbit-hint");
  const audio = document.getElementById('bg-music');
  const toggleBtn = document.getElementById('music-toggle');

  let fadeTimer = 0;

  function startMusic() {
    if (!audio) return;
    clearInterval(fadeTimer);
    audio.muted = false;
    audio.volume = 0.08;

    const playPromise = audio.play();
    if (playPromise && typeof playPromise.then === "function") {
      playPromise
        .then(() => {
          if (toggleBtn) toggleBtn.textContent = "♪";
          let v = 0.08;
          fadeTimer = window.setInterval(() => {
            v = Math.min(0.45, v + 0.05);
            audio.volume = v;
            if (v >= 0.45) clearInterval(fadeTimer);
          }, 120);
        })
        .catch((err) => {
          audio.volume = 0.45;
          if (toggleBtn) toggleBtn.textContent = "✕";
          console.warn("Audio blocked until user gesture:", err);
        });
    }
  }

  if (toggleBtn && audio) {
    toggleBtn.addEventListener("click", () => {
      clearInterval(fadeTimer);
      audio.muted = false;
      if (audio.paused) {
        audio.volume = 0.45;
        audio.play().catch((err) => console.warn("Audio play failed:", err));
        toggleBtn.textContent = "♪";
      } else {
        audio.pause();
        toggleBtn.textContent = "✕";
      }
    });
  }

  const prefersReducedMotion = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  let isTransitioning = false;
  let bokehRaf = 0;
  let burstRaf = 0;
  let hintTimer = 0;

  /* ---------------- Ambient Bokeh Background ---------------- */
  const bokehCtx = bokehCanvas.getContext("2d");
  const bokehParticles = [];

  function initBokeh() {
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    bokehCanvas.width = Math.floor(window.innerWidth * dpr);
    bokehCanvas.height = Math.floor(window.innerHeight * dpr);
    bokehCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    if (bokehParticles.length === 0) {
      const count = prefersReducedMotion ? 16 : 38;
      const palette = [
        "rgba(244, 178, 202, 0.20)",
        "rgba(255, 224, 185, 0.16)",
        "rgba(218, 152, 186, 0.14)",
      ];
      for (let i = 0; i < count; i++) {
        bokehParticles.push({
          x: Math.random() * window.innerWidth,
          y: Math.random() * window.innerHeight,
          r: 2 + Math.random() * 14,
          vx: (Math.random() - 0.5) * 0.22,
          vy: -0.12 - Math.random() * 0.28,
          phase: Math.random() * Math.PI * 2,
          color: palette[i % palette.length],
        });
      }
    }
  }

  function drawBokeh(ts) {
    if (!introScreen.classList.contains("is-active")) {
      bokehRaf = 0;
      return;
    }
    const w = window.innerWidth;
    const h = window.innerHeight;
    bokehCtx.clearRect(0, 0, w, h);

    for (let i = 0; i < bokehParticles.length; i++) {
      const p = bokehParticles[i];
      if (!prefersReducedMotion) {
        p.x += p.vx;
        p.y += p.vy;
        if (p.y < -30) {
          p.y = h + 30;
          p.x = Math.random() * w;
        }
        if (p.x < -30) p.x = w + 30;
        if (p.x > w + 30) p.x = -30;
      }
      const alpha = 0.55 + 0.45 * Math.sin(ts * 0.0014 + p.phase);
      bokehCtx.save();
      bokehCtx.globalAlpha = alpha;
      bokehCtx.fillStyle = p.color;
      bokehCtx.beginPath();
      bokehCtx.arc(p.x, p.y, p.r, 0, Math.PI * 2);
      bokehCtx.fill();
      bokehCtx.restore();
    }
    bokehRaf = requestAnimationFrame(drawBokeh);
  }

  /* ---------------- Warm Light & Particle Burst ---------------- */
  const burstCtx = burstCanvas.getContext("2d");

  function runBurstEffect(originX, originY) {
    if (prefersReducedMotion) return;

    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = window.innerWidth;
    const h = window.innerHeight;
    burstCanvas.width = Math.floor(w * dpr);
    burstCanvas.height = Math.floor(h * dpr);
    burstCtx.setTransform(dpr, 0, 0, dpr, 0, 0);

    const particles = [];
    const colors = ["#ffd9e6", "#fff1d6", "#f497b6", "#ffffff"];
    for (let i = 0; i < 85; i++) {
      const angle = Math.random() * Math.PI * 2;
      const speed = 1.6 + Math.random() * 6.4;
      particles.push({
        x: originX,
        y: originY,
        vx: Math.cos(angle) * speed,
        vy: Math.sin(angle) * speed - 1.2,
        size: 2 + Math.random() * 4.5,
        life: 1.0,
        decay: 0.012 + Math.random() * 0.014,
        color: colors[i % colors.length],
      });
    }

    let glowRadius = 18;
    let glowAlpha = 0.72;

    function tick() {
      burstCtx.clearRect(0, 0, w, h);

      // Expanding warm radial light bloom
      if (glowAlpha > 0.01) {
        const grad = burstCtx.createRadialGradient(
          originX,
          originY,
          0,
          originX,
          originY,
          glowRadius
        );
        grad.addColorStop(0, `rgba(255, 232, 240, ${glowAlpha})`);
        grad.addColorStop(0.45, `rgba(246, 172, 200, ${glowAlpha * 0.45})`);
        grad.addColorStop(1, "rgba(246, 172, 200, 0)");
        burstCtx.fillStyle = grad;
        burstCtx.beginPath();
        burstCtx.arc(originX, originY, glowRadius, 0, Math.PI * 2);
        burstCtx.fill();

        glowRadius += 16;
        glowAlpha *= 0.945;
      }

      let alive = false;
      for (let i = 0; i < particles.length; i++) {
        const p = particles[i];
        if (p.life <= 0) continue;
        alive = true;
        p.x += p.vx;
        p.y += p.vy;
        p.vx *= 0.975;
        p.vy = p.vy * 0.975 + 0.025;
        p.life -= p.decay;

        burstCtx.save();
        burstCtx.globalAlpha = Math.max(0, p.life);
        burstCtx.fillStyle = p.color;
        // Crisp square diamond-art motes
        burstCtx.fillRect(p.x - p.size * 0.5, p.y - p.size * 0.5, p.size, p.size);
        burstCtx.restore();
      }

      if (alive || glowAlpha > 0.015) {
        burstRaf = requestAnimationFrame(tick);
      } else {
        burstCtx.clearRect(0, 0, w, h);
        burstRaf = 0;
      }
    }

    if (burstRaf) cancelAnimationFrame(burstRaf);
    burstRaf = requestAnimationFrame(tick);
  }

  /* ---------------- Open & Replay Sequence ---------------- */
  function showOrbitHint() {
    clearTimeout(hintTimer);
    orbitHint.classList.remove("is-hidden");
    hintTimer = window.setTimeout(() => {
      orbitHint.classList.add("is-hidden");
    }, 5500);
  }

  function openEnvelope() {
    if (isTransitioning) return;
    isTransitioning = true;
    envelopeBtn.disabled = true;
    startMusic();

    const rect = envelopeBtn.getBoundingClientRect();
    const cx = rect.left + rect.width * 0.5;
    const cy = rect.top + rect.height * 0.48;

    if (prefersReducedMotion) {
      introScreen.classList.remove("is-active");
      introScreen.setAttribute("aria-hidden", "true");
      bouquetScreen.classList.add("is-active");
      bouquetScreen.setAttribute("aria-hidden", "false");
      if (window.TulipBouquet) window.TulipBouquet.start(true);
      showOrbitHint();
      isTransitioning = false;
      return;
    }

    // Step 1: Wax seal breaks/fades
    envelopeBtn.classList.add("is-broken");

    // Step 2: Top flap rotates open in 3D
    window.setTimeout(() => {
      envelopeBtn.classList.add("is-opening");
    }, 240);

    // Step 3: Warm particle/light burst & cross-fade to 3D bouquet
    window.setTimeout(() => {
      runBurstEffect(cx, cy);
    }, 760);

    window.setTimeout(() => {
      introScreen.classList.remove("is-active");
      introScreen.setAttribute("aria-hidden", "true");
      bouquetScreen.classList.add("is-active");
      bouquetScreen.setAttribute("aria-hidden", "false");
      if (window.TulipBouquet) window.TulipBouquet.start(false);
      showOrbitHint();
      isTransitioning = false;
    }, 1150);
  }

  function replayIntro() {
    if (isTransitioning) return;
    clearTimeout(hintTimer);
    if (window.TulipBouquet) window.TulipBouquet.stop();

    bouquetScreen.classList.remove("is-active");
    bouquetScreen.setAttribute("aria-hidden", "true");

    envelopeBtn.classList.remove("is-broken", "is-opening");
    envelopeBtn.disabled = false;

    introScreen.classList.add("is-active");
    introScreen.setAttribute("aria-hidden", "false");
    if (!bokehRaf) bokehRaf = requestAnimationFrame(drawBokeh);
  }

  /* ---------------- Boot ---------------- */
  window.addEventListener("resize", initBokeh);
  initBokeh();
  bokehRaf = requestAnimationFrame(drawBokeh);

  if (window.TulipBouquet) {
    window.TulipBouquet.init(bouquetCanvas);
  }

  envelopeBtn.addEventListener("click", openEnvelope);
  replayBtn.addEventListener("click", replayIntro);
})();
