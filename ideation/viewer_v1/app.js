// Living Light - viewer logic.
(function () {
  const L = window.LL;
  const $ = s => document.querySelector(s);
  const canvas = $("#gl"), overlay = $("#overlay");
  // WebGL2 drives the live preview. Where it is unavailable the viewer falls
  // back to physically rendered frames baked at fixed intervals, so the demo
  // still works end to end with no GPU and no server of any kind.
  let R = null, FALLBACK = false;
  try { R = new window.LLRenderer(canvas); }
  catch (e) {
    if (window.LL_FRAMES) {
      FALLBACK = true;
      console.warn("[Living Light] " + e.message + " - using baked frames.");
    } else {
      const d = document.createElement("div");
      d.className = "err";
      d.textContent = "Living Light needs WebGL2. " + e.message;
      $("#wrap").appendChild(d);
      return;
    }
  }

  const designs = L.designs;
  const dsel = $("#design");
  designs.forEach((d, i) => {
    const o = document.createElement("option");
    o.value = d.name;
    o.textContent = d.name.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    dsel.appendChild(o);
  });

  const S = {
    t: 13.0, playing: false, speed: 1, moonOn: true, cinematic: true,
    design: designs[0].name, mode: "phys", dragging: false, quality: 1,
  };

  // ---- refined keyframes (added once Gates 4/5 produce them) ----
  // Populated by refined_data.js when Gates 4/5 have produced frames. Loading
  // it as a script (rather than fetch) keeps the viewer working from file://.
  const REFINED = window.LL_REFINED || null;
  if (REFINED) {
    const msel = $("#mode");
    for (const m of REFINED.modes) {
      const o = document.createElement("option");
      o.value = m.key; o.textContent = m.label;
      msel.appendChild(o);
    }
  }

  function fmtTime(t) {
    const h = Math.floor(t) % 24, m = Math.round((t - Math.floor(t)) * 60);
    const hh = m === 60 ? (h + 1) % 24 : h, mm = m === 60 ? 0 : m;
    return String(hh).padStart(2, "0") + ":" + String(mm).padStart(2, "0");
  }

  function phaseOf(st) {
    const a = st.sun_alt;
    if (a > 30) return "Midday";
    if (a > 10) return st.sun_az < 180 ? "Morning" : "Afternoon";
    if (a > 0) return st.sun_az < 180 ? "Sunrise" : "Sunset";
    if (a > -6) return st.sun_az < 180 ? "Dawn" : "Dusk";
    if (a > -18) return "Twilight";
    return st.moon_alt > 0 ? "Moonlit night" : "Deep night";
  }

  function lux(e) {
    const v = e * L.lux_ref;
    if (v >= 1000) return (v / 1000).toFixed(v >= 10000 ? 0 : 1) + " klx";
    if (v >= 1) return v.toFixed(1) + " lx";
    if (v >= 0.001) return v.toFixed(3) + " lx";
    return v.toExponential(1) + " lx";
  }

  const cur = () => designs.find(d => d.name === S.design);

  function nearestRefined(mode, t) {
    if (!REFINED) return null;
    const m = REFINED.modes.find(x => x.key === mode);
    if (!m) return null;
    const fs = m.frames.filter(f => f.design === S.design);
    if (!fs.length) return null;
    let best = fs[0], bd = 1e9;
    for (const f of fs) {
      const d = Math.min(Math.abs(f.t - t), 24 - Math.abs(f.t - t));
      if (d < bd) { bd = d; best = f; }
    }
    return { frame: best, dist: bd };
  }

  let fps = 0, lastFrame = performance.now();

  const baseImg = document.getElementById("base");

  function nearestBaked(t) {
    const F = window.LL_FRAMES;
    if (!F) return null;
    const fs = F.frames.filter(f => f.design === S.design
      && f.exposure === (S.cinematic ? "cinematic" : "fixed"));
    if (!fs.length) return null;
    let best = fs[0], bd = 1e9;
    for (const f of fs) {
      const d = Math.min(Math.abs(f.t - t), 24 - Math.abs(f.t - t));
      if (d < bd) { bd = d; best = f; }
    }
    return best;
  }

  function render() {
    const st = window.SunSky.state(S.t);
    const d = cur();
    const ev = S.cinematic ? st.ev : 0;
    const exposure = L.exposure_fixed * Math.pow(2, ev);

    if (FALLBACK) {
      const f = nearestBaked(S.t);
      if (f) { baseImg.src = f.file; baseImg.style.opacity = 1; }
    } else {
    const q = S.quality;
    R.draw(st, {
      design: S.design, exposure, ambK: d.ambient_calibration,
      moonOn: S.moonOn, meanTau: d.mean_tau_rgb,
      shadow: q < 1 ? 6 : 16, area: q < 1 ? 36 : 100,
      scale: q < 1 ? 0.5 : Math.min(window.devicePixelRatio || 1, 2),
    });
    }

    // --- HUD ---
    $("#clock").textContent = fmtTime(S.t);
    $("#phase").textContent = phaseOf(st);
    const dom = S.moonOn ? st.dominant : (st.dominant === "moon" ? "sky" : st.dominant);
    const icon = { sun: "☀", moon: "☾", sky: "✧" }[dom];
    $("#src-badge").innerHTML =
      `<span class="badge ${dom}"><span class="dot"></span>${icon} ${dom}</span>`;
    $("#r-dom").textContent = dom;
    $("#r-sun").textContent = st.sun_alt > -0.833
      ? `${st.sun_alt.toFixed(1)}° alt, ${st.sun_az.toFixed(0)}° az` : "below horizon";
    $("#r-moon").textContent = (S.moonOn && st.moon_alt > -0.833)
      ? `${st.moon_alt.toFixed(1)}° alt, ${st.moon_az.toFixed(0)}° az`
      : (S.moonOn ? "below horizon" : "disabled");
    const inc = st.sun_E * st.sun_cos_window
      + (S.moonOn ? st.moon_E * st.moon_cos_window : 0) + 0.5 * st.sky_E;
    $("#r-inc").textContent = lux(inc);
    $("#r-exp").textContent = S.cinematic
      ? `cinematic +${ev.toFixed(1)} EV` : "fixed (physical)";
    $("#r-fps").textContent = FALLBACK ? "baked frames (no WebGL2)"
      : S.mode !== "phys" ? "cached frame"
      : (S.playing ? `live · ${fps.toFixed(0)} fps` : "live ray trace");

    // --- refined overlay ---
    let note;
    if (FALLBACK) {
      overlay.classList.remove("on");
      note = `<b>Baked physical frames.</b> This browser has no WebGL2, so the
        viewer is showing physically rendered frames at
        ${window.LL_FRAMES.step_minutes}-minute steps rather than ray tracing live.
        Every frame is a real render of the lighting state at its own time.`;
    } else if (S.mode === "phys") {
      overlay.classList.remove("on");
      note = `<b>Live physical render.</b> Every pixel is ray-traced in your browser at this
        exact minute: the sun and moon positions come from a NOAA solar-position
        calculation for ${L.site.name} on ${L.site.date.join("-")}, and coloured light is
        traced back through the individual glass cells. Nothing here is a cached image.`;
    } else {
      const nr = nearestRefined(S.mode, S.t);
      if (nr) {
        overlay.src = nr.frame.file;
        overlay.classList.add("on");
        const mins = Math.round(nr.dist * 60);
        const m = REFINED.modes.find(x => x.key === S.mode);
        note = `<b>${m.label} — cached frame for ${fmtTime(nr.frame.t)}</b>` +
          (mins > 0 ? `, shown while the slider reads ${fmtTime(S.t)}
            (${mins} min away).` : ".") +
          ` ${m.note} The live physical preview underneath is still exact for ${fmtTime(S.t)};
          switch back to see it.`;
      } else {
        overlay.classList.remove("on");
        note = "No cached frames for this design in this mode.";
      }
    }
    if (!S.cinematic) {
      note += ` <b>Fixed exposure</b>: one constant for every hour, so brightness is
        physically comparable — which is why the moonlit scene is almost black.`;
    } else if (ev > 6) {
      note += ` Night is printed <b>+${ev.toFixed(1)} stops</b> brighter than noon; the
        physical sun-to-full-moon ratio of ~3.0×10⁵:1 is preserved in the model and
        still reads as about 7:1 on screen.`;
    }
    $("#note").innerHTML = note;
  }

  // ---- interaction ----
  const slider = $("#time");
  let idleTimer = null;
  function setT(t, fromSlider) {
    S.t = ((t % 24) + 24) % 24;
    if (!fromSlider) slider.value = Math.round(S.t * 60);
    render();
  }
  slider.addEventListener("input", () => {
    S.quality = 0;
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => { S.quality = 1; render(); }, 170);
    setT(+slider.value / 60, true);
  });

  $("#play").addEventListener("click", e => {
    S.playing = !S.playing;
    e.target.setAttribute("aria-pressed", S.playing);
    e.target.textContent = S.playing ? "❚❚ Pause" : "▶ Play";
    if (S.playing) { last = performance.now(); requestAnimationFrame(loop); }
  });
  $("#speed").addEventListener("change", e => { S.speed = +e.target.value; });
  $("#moon").addEventListener("click", e => {
    S.moonOn = !S.moonOn;
    e.target.setAttribute("aria-pressed", S.moonOn);
    e.target.textContent = S.moonOn ? "Sun + moon" : "Sun only";
    render();
  });
  $("#expo").addEventListener("click", e => {
    S.cinematic = !S.cinematic;
    e.target.setAttribute("aria-pressed", S.cinematic);
    e.target.textContent = S.cinematic ? "Cinematic" : "Fixed";
    render();
  });
  $("#design").addEventListener("change", e => { S.design = e.target.value; render(); });
  const setUI = hidden => {
    document.body.classList.toggle("ui-hidden", hidden);
    $("#hideui").setAttribute("aria-pressed", hidden);
  };
  $("#hideui").addEventListener("click", () => setUI(true));
  $("#showui").addEventListener("click", () => setUI(false));
  $("#info").addEventListener("click", e => {
    const on = !document.body.classList.contains("show-note");
    document.body.classList.toggle("show-note", on);
    e.target.setAttribute("aria-pressed", on);
  });
  $("#mode").addEventListener("change", e => { S.mode = e.target.value; render(); });
  window.addEventListener("resize", () => render());
  window.addEventListener("keydown", e => {
    if (e.key === "ArrowLeft") { setT(S.t - (e.shiftKey ? 1 : 1 / 12)); e.preventDefault(); }
    if (e.key === "ArrowRight") { setT(S.t + (e.shiftKey ? 1 : 1 / 12)); e.preventDefault(); }
    if (e.key === " ") { $("#play").click(); e.preventDefault(); }
    if (e.key === "h" || e.key === "H") {
      setUI(!document.body.classList.contains("ui-hidden"));
    }
  });

  let last = performance.now();
  function loop(now) {
    const dt = (now - last) / 1000; last = now;
    fps = fps * 0.9 + (1 / Math.max(dt, 1e-4)) * 0.1;
    if (S.playing) {
      setT(S.t + dt * S.speed * (24 / 60));   // 1x = a full day in one minute
      requestAnimationFrame(loop);
    }
  }

  // ---- boot ----
  (FALLBACK ? Promise.resolve()
            : Promise.all(designs.map(d => R.loadTexture(d.name, d.texture))))
    .then(() => {
      render();
      // self-check: the JS astronomy must reproduce the Python model
      const ref = window.LL_SUNREF;
      if (!ref) return;
      let worst = 0, worstE = 0;
      for (const r of ref) {
        const s = window.SunSky.state(r.t);
        worst = Math.max(worst, Math.abs(s.sun_alt - r.sun_alt),
          Math.abs(s.moon_alt - r.moon_alt));
        const rel = (a, b) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-12);
        worstE = Math.max(worstE, rel(s.sun_E, r.sun_E), rel(s.sky_E, r.sky_E));
      }
      window.LL_SELFCHECK = { max_alt_error_deg: worst, max_rel_E_error: worstE };
      console.log("[Living Light] astronomy self-check vs Python: max altitude error "
        + worst.toFixed(6) + " deg, max relative irradiance error "
        + worstE.toExponential(2));
    })
    .catch(e => {
      const d = document.createElement("div");
      d.className = "err"; d.textContent = e.message;
      $("#wrap").appendChild(d);
    });
})();
