// Living Light - JS port of src/sunsky.py.
// Kept deliberately line-for-line with the Python so the browser preview and
// the offline renderer agree; verified at load against sunsky_reference.json.
(function () {
  const D2R = Math.PI / 180, R2D = 180 / Math.PI;
  const L = window.LL;

  function julianDay(y, m, d, hourUTC) {
    if (m <= 2) { y -= 1; m += 12; }
    const a = Math.floor(y / 100), b = 2 - a + Math.floor(a / 4);
    return Math.floor(365.25 * (y + 4716)) + Math.floor(30.6001 * (m + 1))
      + d + b - 1524.5 + hourUTC / 24;
  }

  function sunDecEqtime(jd) {
    const T = (jd - 2451545.0) / 36525.0;
    const L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360;
    const M = 357.52911 + T * (35999.05029 - 0.0001537 * T);
    const e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T);
    const Mr = M * D2R;
    const C = Math.sin(Mr) * (1.914602 - T * (0.004817 + 0.000014 * T))
      + Math.sin(2 * Mr) * (0.019993 - 0.000101 * T)
      + Math.sin(3 * Mr) * 0.000289;
    const trueLong = L0 + C;
    const omega = 125.04 - 1934.136 * T;
    const lam = trueLong - 0.00569 - 0.00478 * Math.sin(omega * D2R);
    const eps0 = 23 + (26 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60) / 60;
    const eps = eps0 + 0.00256 * Math.cos(omega * D2R);
    const dec = Math.asin(Math.sin(eps * D2R) * Math.sin(lam * D2R)) * R2D;
    const y2 = Math.pow(Math.tan(eps / 2 * D2R), 2);
    const L0r = L0 * D2R;
    const eqt = 4 * R2D * (y2 * Math.sin(2 * L0r) - 2 * e * Math.sin(Mr)
      + 4 * e * y2 * Math.sin(Mr) * Math.cos(2 * L0r)
      - 0.5 * y2 * y2 * Math.sin(4 * L0r) - 1.25 * e * e * Math.sin(2 * Mr));
    return { dec, eqt };
  }

  function altaz(decDeg, haDeg, latDeg) {
    const phi = latDeg * D2R, d = decDeg * D2R, H = haDeg * D2R;
    let s = Math.sin(phi) * Math.sin(d) + Math.cos(phi) * Math.cos(d) * Math.cos(H);
    s = Math.max(-1, Math.min(1, s));
    const h = Math.asin(s);
    const az = Math.atan2(-Math.sin(H) * Math.cos(d),
      Math.cos(phi) * Math.sin(d) - Math.sin(phi) * Math.cos(d) * Math.cos(H));
    return [h * R2D, (az * R2D + 360) % 360];
  }

  function direction(altDeg, azDeg) {
    const h = altDeg * D2R, a = azDeg * D2R;
    return [Math.cos(h) * Math.sin(a), Math.sin(h), Math.cos(h) * Math.cos(a)];
  }

  function airMass(altDeg) {
    const h = Math.max(altDeg, -2);
    return 1 / (Math.sin(h * D2R) + 0.50572 * Math.pow(h + 6.07995, -1.6364));
  }

  function extinction(am) {
    return L.tau_rgb.map(t => Math.exp(-am * t));
  }

  function normCol(c) {
    const m = Math.max(c[0], c[1], c[2], 1e-9);
    return [c[0] / m, c[1] / m, c[2] / m];
  }

  function interpLog(x, xs, ys) {
    if (x <= xs[0]) return ys[0];
    if (x >= xs[xs.length - 1]) return ys[ys.length - 1];
    for (let i = 1; i < xs.length; i++) {
      if (x <= xs[i]) {
        const f = (x - xs[i - 1]) / (xs[i] - xs[i - 1]);
        return Math.exp(Math.log(ys[i - 1]) * (1 - f) + Math.log(ys[i]) * f);
      }
    }
    return ys[ys.length - 1];
  }

  function skyHorizontalLux(a) {
    let lux = interpLog(a, L.twilight_alt, L.twilight_lux);
    if (a > 5) {
      const high = 1.3e4 * Math.pow(Math.max(Math.sin(Math.max(a, 0) * D2R), 0), 0.6);
      lux = Math.max(lux, high);
    }
    return Math.max(lux, L.starlight_lux);
  }

  function state(tHours) {
    const S = L.site, dte = S.date;
    const jd = julianDay(dte[0], dte[1], dte[2], tHours - S.tz_hours);
    const { dec, eqt } = sunDecEqtime(jd);
    const tst = ((tHours * 60 + eqt + 4 * S.lon_deg - 60 * S.tz_hours) % 1440 + 1440) % 1440;
    const ha = tst / 4 - 180;
    const [sAlt, sAz] = altaz(dec, ha, S.lat_deg);
    // moon hour angle = sun's + 180 deg, wrapped to [-180, 180].
    // (ha + 180 + 180) % 360 - 180 == (ha + 360) % 360 - 180; the extra
    // +180 that used to be here cancelled the offset and put the moon on
    // top of the sun.
    const mHa = ((ha + 360) % 360) - 180;
    const [mAlt, mAz] = altaz(-dec, mHa, S.lat_deg);

    const amS = airMass(sAlt);
    const dni = L.solar_constant * Math.pow(0.7, Math.pow(Math.min(Math.max(amS, 1), 40), 0.678));
    let sunLux = sAlt > -0.833 ? dni * L.luminous_efficacy : 0;
    { const x = Math.max(0, Math.min(1, (sAlt + 0.833) / 2.0)); sunLux *= x * x * (3 - 2 * x); }   // sunsky.py HORIZON_FADE_DEG
    const sunRGB = normCol(extinction(Math.min(Math.max(amS, 1), 40)));

    const amM = airMass(mAlt);
    let moonLux = mAlt > -0.833
      ? L.full_moon_normal_lux * Math.exp(-(Math.min(Math.max(amM, 1), 40) - 1) * 0.21) : 0;
    { const x = Math.max(0, Math.min(1, (mAlt + 0.833) / 2.0)); moonLux *= x * x * (3 - 2 * x); }   // sunsky.py HORIZON_FADE_DEG
    const em = extinction(Math.min(Math.max(amM, 1), 40));
    const moonRGB = normCol([em[0] * 1.0, em[1] * 0.93, em[2] * 0.84]);

    let skyLux = skyHorizontalLux(sAlt);
    const mixf = Math.max(0, Math.min(1, (8 - sAlt) / 14));
    const blue = [0.40, 0.62, 1.00];
    let skyRGB = normCol([0, 1, 2].map(i => blue[i] * (1 - mixf) + sunRGB[i] * mixf));
    const night = Math.max(0, Math.min(1, (-4 - sAlt) / 8));
    const moonlit = Math.max(0, Math.min(1, moonLux / L.full_moon_normal_lux));
    const nrgb = [0, 1, 2].map(i =>
      [0.42, 0.56, 1.00][i] * moonlit + [0.30, 0.38, 0.75][i] * (1 - moonlit));
    skyRGB = normCol([0, 1, 2].map(i => skyRGB[i] * (1 - night) + nrgb[i] * night));
    skyLux += 0.22 * moonLux * Math.max(Math.sin(mAlt * D2R), 0);

    const sDir = direction(sAlt, sAz), mDir = direction(mAlt, mAz);
    const sCos = Math.max(-sDir[2], 0), mCos = Math.max(-mDir[2], 0);
    const st = {
      t: tHours, sun_alt: sAlt, sun_az: sAz, moon_alt: mAlt, moon_az: mAz,
      sun_dir: sDir, moon_dir: mDir, sun_rgb: sunRGB, moon_rgb: moonRGB,
      sky_rgb: skyRGB,
      sun_E: sunLux / L.lux_ref, moon_E: moonLux / L.lux_ref, sky_E: skyLux / L.lux_ref,
      sun_cos_window: sCos, moon_cos_window: mCos,
    };
    const eS = st.sun_E * sCos, eM = st.moon_E * mCos, eK = st.sky_E * 0.5;
    st.dominant = eS >= eM && eS >= eK ? "sun" : (eM >= eK ? "moon" : "sky");
    st.window_incidence = eS + eM + eK;
    st.ev = Math.max(0, Math.min(16,
      L.cinematic_gamma * Math.log2(L.e_noon_reference / Math.max(st.window_incidence, 1e-9))));
    return st;
  }

  window.SunSky = { state, direction, airMass };
})();
