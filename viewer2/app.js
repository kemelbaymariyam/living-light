(function () {
  const L = window.LL, $ = s => document.querySelector(s);
  const canvas = $("#gl");
  let R;
  try { R = new window.LLRenderer(canvas); }
  catch (e) {
    const d = document.createElement("div"); d.className = "err";
    d.textContent = "Living Light needs WebGL2. " + e.message;
    $("#wrap").appendChild(d); console.error(e); return;
  }
  const dsel = $("#design");
  L.designs.forEach(d => {
    const o = document.createElement("option");
    o.value = d.name;
    o.textContent = d.name.replace(/_/g, " ").replace(/\b\w/g, c => c.toUpperCase());
    dsel.appendChild(o);
  });
  const tsel = $("#season");
  L.dates.forEach(d => {
    const o = document.createElement("option");
    o.value = d.key; o.textContent = d.label; tsel.appendChild(o);
  });

  const S = { t: 13.0, playing: false, speed: 1, moonOn: true, cinematic: true,
              design: L.designs[0].name, season: "fullmoon", quality: 1 };
  const curD = () => L.designs.find(d => d.name === S.design);
  const curSeason = () => L.dates.find(d => d.key === S.season);

  function setDate() { window.LL.site.date = curSeason().date; }
  const fmt = t => {
    let h = Math.floor(t) % 24, m = Math.round((t - Math.floor(t)) * 60);
    if (m === 60) { m = 0; h = (h + 1) % 24; }
    return String(h).padStart(2, "0") + ":" + String(m).padStart(2, "0");
  };
  function phase(st) {
    const a = st.sun_alt;
    if (a > 30) return "Midday";
    if (a > 10) return st.sun_az < 180 ? "Morning" : "Afternoon";
    if (a > 0) return st.sun_az < 180 ? "Sunrise" : "Sunset";
    if (a > -6) return st.sun_az < 180 ? "Dawn" : "Dusk";
    if (a > -18) return "Twilight";
    return st.moon_alt > 0 ? "Moonlit night" : "Deep night";
  }
  const lux = e => {
    const v = e * L.lux_ref;
    if (v >= 1000) return (v / 1000).toFixed(v >= 10000 ? 0 : 1) + " klx";
    if (v >= 1) return v.toFixed(1) + " lx";
    if (v >= 1e-3) return v.toFixed(3) + " lx";
    return v.toExponential(1) + " lx";
  };
  // is the body's disc inside the window as seen from the camera?
  function discVisible(st, key) {
    const c = L.scene.camera, e = c.eye, W = L.scene.window_rect;
    const d = st[key + "_dir"];
    if (st[key + "_E"] <= 0 || d[2] >= 0) return false;
    const s = -e[2] / d[2];
    if (s <= 0) return false;
    const x = e[0] + s * d[0], y = e[1] + s * d[1];
    return x > W[0] && x < W[2] && y > W[1] && y < W[3];
  }

  const CANDLE_SCHEDULE = [[16.75, 21.5]];   // evening prayer only (render2.CANDLE_SCHEDULE)
  function candlesOn(t) {
    t = ((t % 24) + 24) % 24;
    let on = 0;
    for (const [a, b] of CANDLE_SCHEDULE)
      if (t >= a && t < b) on = Math.max(on, 1);
      else if (t >= b && t < b + 0.75) { const x = (t - b) / 0.75; on = Math.max(on, Math.pow(2, -12 * x * x * (3 - 2 * x))); }   // render2.candles_on
    return on;
  }
  let fps = 0, lastMs = 0;
  function render() {
    setDate();
    const st = window.SunSky.state(S.t), d = curD();
    // candles burn during morning and evening prayer (render2.candles_on); the exposure meters them too
    const cOn = candlesOn(S.t), W = L.scene;
    const aWin = W.win_w * (W.win_h - W.win_w / 2) + 0.5 * Math.PI * (W.win_w / 2) ** 2;
    const Wv = Object.assign({}, W, (d.variant && L.variants && L.variants[d.variant]) || {});
    const cdSum = (Wv.candles ? 2 * Wv.candle_cd : 0) + (Wv.sconces ? 2 * Wv.n_pilasters * Wv.sconce_cd : 0)
                + (Wv.votives ? 2 * 3 * 5 * Wv.votive_cd : 0);
    const eTot = st.window_incidence + cOn * 4 * Math.PI * cdSum * 1e-5 / (0.5 * aWin);
    const evC = Math.max(0, Math.min(21.0, L.cinematic_gamma * Math.log2(L.e_noon_reference / Math.max(eTot, 1e-9))));
    const ev = S.cinematic ? evC : 0;
    const q = S.quality;
    const t0 = performance.now();
    R.draw(st, { design: S.design, exposure: L.exposure_fixed * Math.pow(2, ev),
                 ambK: d.ambient_calibration, moonOn: S.moonOn, glassScatter: 1.0,
                 meanTau: d.mean_tau_rgb,
                 marchSteps: q < 1 ? 56 : 110, shadowSteps: q < 1 ? 14 : 30,
                 beamSamples: q < 1 ? 5 : 12, areaN: q < 1 ? 6 : 10, shaftSteps: q < 1 ? 24 : 64,
                 candleOn: cOn, variant: d.variant || "a",
                 scale: q < 1 ? 0.5 : Math.min(window.devicePixelRatio || 1, 1.6) });
    lastMs = performance.now() - t0;
    fps = fps ? fps * 0.8 + (1000 / Math.max(lastMs, 1)) * 0.2 : 1000 / Math.max(lastMs, 1);

    $("#clock").textContent = fmt(S.t);
    $("#phase").textContent = phase(st);
    const dom = S.moonOn ? st.dominant : (st.dominant === "moon" ? "sky" : st.dominant);
    $("#src-badge").innerHTML =
      `<span class="badge ${dom}"><span class="dot"></span>${{sun:"☀",moon:"☾",sky:"✧"}[dom]} ${dom}</span>`;
    $("#r-dom").textContent = dom;
    $("#r-sun").textContent = st.sun_alt > -0.833
      ? `${st.sun_alt.toFixed(1)}° alt, ${st.sun_az.toFixed(0)}° az` : "below horizon";
    $("#r-moon").textContent = (S.moonOn && st.moon_alt > -0.833)
      ? `${st.moon_alt.toFixed(1)}° alt, ${st.moon_az.toFixed(0)}° az`
      : (S.moonOn ? "below horizon" : "disabled");
    const inc = st.sun_E * st.sun_cos_window
      + (S.moonOn ? st.moon_E * st.moon_cos_window : 0) + 0.5 * st.sky_E;
    $("#r-inc").textContent = lux(inc);
    $("#r-exp").textContent = S.cinematic ? `cinematic +${ev.toFixed(1)} EV` : "fixed (physical)";
    const sv = discVisible(st, "sun"), mv = S.moonOn && discVisible(st, "moon");
    $("#r-disc").textContent = sv ? "sun in the window" : (mv ? "moon in the window" : "—");
    $("#r-fps").textContent = `${lastMs.toFixed(0)} ms` + (S.playing ? ` · ${fps.toFixed(0)} fps` : "");

    let note = `<b>Live physical render.</b> Sphere-traced in your browser at this exact
      minute. ${curSeason().note}`;
    if (sv || mv) note += ` <b>The ${sv ? "sun" : "moon"} is geometrically inside the
      window right now</b> and is being filtered by whichever glass cells it is behind —
      this is the real astronomical body, not the window's painted sun-and-moon motif.`;
    if (!S.cinematic) note += ` <b>Fixed exposure</b>: one constant for every hour, so
      the moonlit scene is physically far darker.`;
    else if (ev > 6) note += ` Night is printed <b>+${ev.toFixed(1)} stops</b> brighter;
      the physical sun-to-full-moon ratio of ~3×10⁵:1 still reads as about 7:1 on screen.`;
    $("#note").innerHTML = note;
  }

  const slider = $("#time");
  let idle = null;
  function setT(t, fromSlider) {
    S.t = ((t % 24) + 24) % 24;
    if (!fromSlider) slider.value = Math.round(S.t * 60);
    render();
  }
  slider.addEventListener("input", () => {
    S.quality = 0; clearTimeout(idle);
    idle = setTimeout(() => { S.quality = 1; render(); }, 180);
    setT(+slider.value / 60, true);
  });
  $("#play").addEventListener("click", e => {
    S.playing = !S.playing;
    e.target.setAttribute("aria-pressed", S.playing);
    e.target.textContent = S.playing ? "❚❚ Pause" : "▶ Play";
    if (S.playing) { last = performance.now(); requestAnimationFrame(loop); }
  });
  $("#speed").addEventListener("change", e => S.speed = +e.target.value);
  $("#moon").addEventListener("click", e => {
    S.moonOn = !S.moonOn; e.target.setAttribute("aria-pressed", S.moonOn);
    e.target.textContent = S.moonOn ? "Sun + moon" : "Sun only"; render();
  });
  $("#expo").addEventListener("click", e => {
    S.cinematic = !S.cinematic; e.target.setAttribute("aria-pressed", S.cinematic);
    e.target.textContent = S.cinematic ? "Cinematic" : "Fixed"; render();
  });
  $("#design").addEventListener("change", e => { S.design = e.target.value; render(); });
  $("#season").addEventListener("change", e => { S.season = e.target.value; render(); });
  const setUI = h => { document.body.classList.toggle("ui-hidden", h); };
  $("#hideui").addEventListener("click", () => setUI(true));
  $("#showui").addEventListener("click", () => setUI(false));
  $("#info").addEventListener("click", e => {
    const on = !document.body.classList.contains("show-note");
    document.body.classList.toggle("show-note", on);
    e.target.setAttribute("aria-pressed", on);
  });
  window.addEventListener("resize", render);
  window.addEventListener("keydown", e => {
    if (e.key === "ArrowLeft") { setT(S.t - (e.shiftKey ? 1 : 1/12)); e.preventDefault(); }
    if (e.key === "ArrowRight") { setT(S.t + (e.shiftKey ? 1 : 1/12)); e.preventDefault(); }
    if (e.key === " ") { $("#play").click(); e.preventDefault(); }
    if (e.key === "h" || e.key === "H") setUI(!document.body.classList.contains("ui-hidden"));
  });
  let last = performance.now();
  function loop(now) {
    const dt = (now - last) / 1000; last = now;
    if (S.playing) { setT(S.t + dt * S.speed * (24 / 60)); requestAnimationFrame(loop); }
  }

  Promise.all(L.designs.flatMap(d => [R.loadTexture(d.name, d.texture, true),
                                      R.loadTexture(d.name + "_s", d.surface, true)])
    .concat([R.loadTexture("chapel_wall", "tex_fresco.jpg", true), R.loadTexture("chapel_floor", "tex_floor.jpg", true),
             R.loadTexture("chapel_vault", "tex_vault.jpg", true), R.loadTexture("chapel_stone", "tex_stone.jpg", true),
             R.loadTexture("bronze", "tex_bronze.jpg", true), R.loadTexture("altar_frontal", "tex_altar_frontal.jpg", true),
             R.loadTexture("altar_linen", "tex_altar_linen.jpg", true)])
    // each chapel setting's own paintings, from viewer2/<variant>/ (missing ones fall back to the shared ones)
    .concat(Object.keys(L.variants || {}).flatMap(v => [
      R.loadOptional("chapel_wall_" + v, v + "/tex_fresco.jpg", true),
      R.loadOptional("chapel_vault_" + v, v + "/tex_vault.jpg", true),
      R.loadOptional("altar_frontal_" + v, v + "/tex_altar_frontal.jpg", true),
      R.loadOptional("carpet_" + v, v + "/tex_carpet.jpg", true)])))
    .then(() => {
      render();
      const ref = window.LL_SUNREF; if (!ref) return;
      let wa = 0, we = 0;
      const rel = (a, b) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-12);
      const save = window.LL.site.date; window.LL.site.date = [2026, 3, 20];
      for (const r of ref) {
        const s = window.SunSky.state(r.t);
        wa = Math.max(wa, Math.abs(s.sun_alt - r.sun_alt), Math.abs(s.moon_alt - r.moon_alt));
        we = Math.max(we, rel(s.sun_E, r.sun_E), rel(s.sky_E, r.sky_E));
      }
      window.LL.site.date = save;
      window.LL_SELFCHECK = { max_alt_error_deg: wa, max_rel_E_error: we };
      console.log("[Living Light v2] astronomy self-check: max altitude error "
        + wa.toFixed(8) + " deg, max relative irradiance error " + we.toExponential(2));
    })
    .catch(e => {
      const d = document.createElement("div"); d.className = "err";
      d.textContent = e.message; $("#wrap").appendChild(d); console.error(e);
    });
})();
