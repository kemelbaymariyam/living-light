"""Living Light - Stage 2a: where the light comes from, and how much of it.

This is a *documented astronomical approximation*, not an artistic day cycle.

  * Solar position follows the NOAA Solar Calculator formulation (Meeus,
    "Astronomical Algorithms", ch. 25), accurate to well under a degree.
  * The moon is an **idealised exact full moon**: its ecliptic longitude is
    taken as the sun's + 180 degrees, so its declination is -delta_sun and its
    hour angle is H_sun + 12 h. The real moon's 5.14 deg orbital inclination
    and its libration are ignored. This is stated as an approximation; it is
    exact only for a full moon lying on the ecliptic.
  * Irradiance uses the Kasten-Young air mass with the Meinel clear-sky
    attenuation 1361 * 0.7^(AM^0.678) W/m^2, converted at 105 lm/W.
  * Colour comes from per-channel Rayleigh extinction, so low sun reddens
    because of the physics rather than because of a hand-drawn gradient.
  * Twilight and night follow published horizontal-illuminance anchor points
    (sun at 0 deg ~ 400 lx, -6 deg ~ 3.4 lx, -12 deg ~ 8e-3 lx, -18 deg ~
    6e-4 lx, starlit night ~ 2e-3 lx including airglow), log-interpolated.
  * Full moon at the zenith gives ~0.32 lx normal illuminance.

All illuminances are returned relative to 1.0 == 100,000 lx, the normal-
incidence illuminance of the sun at air mass 1. The sun : full-moon ratio that
falls out of this is about 3.1e5 : 1 and is *not* fudged; the demo's night
view is made visible with an explicitly labelled exposure change instead.

World axes: +X east, +Y up, +Z north (right-handed). The chapel's window is in
the z = 0 wall with its outward normal pointing south, (0, 0, -1).
"""
import math

import numpy as np

# --- site and date --------------------------------------------------------- #
SITE = {
    "name": "KAIST, Daejeon, Korea",
    "lat_deg": 36.3721,
    "lon_deg": 127.3604,
    "tz_hours": 9.0,              # KST, no summer time
    "date": (2026, 2, 1),         # full moon (exact 2026-02-02 07:09 KST): low winter sun by day + full moon at night
    "window_faces": "south",
}

SOLAR_CONSTANT = 1361.0           # W/m^2
LUMINOUS_EFFICACY = 105.0         # lm/W for direct sunlight
LUX_REF = 1.0e5                   # 1.0 in our units

# Rayleigh optical depth at sea level near 610 / 550 / 465 nm
TAU_RGB = np.array([0.0630, 0.0975, 0.2060])

# horizontal illuminance (lux) vs solar elevation (deg), log-interpolated
TWILIGHT_ALT = np.array([-18.0, -12.0, -6.0, -0.833, 0.0, 5.0])
TWILIGHT_LUX = np.array([6.0e-4, 8.0e-3, 3.4, 3.0e2, 4.0e2, 2.6e3])
STARLIGHT_LUX = 2.0e-3            # moonless night sky incl. airglow

FULL_MOON_NORMAL_LUX = 0.32       # at the zenith, clear sky


# --------------------------------------------------------------------------- #
def julian_day(y, m, d, hour_utc):
    if m <= 2:
        y, m = y - 1, m + 12
    a = y // 100
    b = 2 - a + a // 4
    return (math.floor(365.25 * (y + 4716)) + math.floor(30.6001 * (m + 1))
            + d + b - 1524.5 + hour_utc / 24.0)


def _sun_dec_eqtime(jd):
    """Solar declination (deg) and equation of time (minutes). NOAA / Meeus."""
    T = (jd - 2451545.0) / 36525.0
    L0 = (280.46646 + T * (36000.76983 + T * 0.0003032)) % 360.0
    M = 357.52911 + T * (35999.05029 - 0.0001537 * T)
    e = 0.016708634 - T * (0.000042037 + 0.0000001267 * T)
    Mr = np.radians(M)
    C = (np.sin(Mr) * (1.914602 - T * (0.004817 + 0.000014 * T))
         + np.sin(2 * Mr) * (0.019993 - 0.000101 * T)
         + np.sin(3 * Mr) * 0.000289)
    true_long = L0 + C
    omega = 125.04 - 1934.136 * T
    lam = true_long - 0.00569 - 0.00478 * np.sin(np.radians(omega))
    eps0 = 23.0 + (26.0 + (21.448 - T * (46.815 + T * (0.00059 - T * 0.001813))) / 60.0) / 60.0
    eps = eps0 + 0.00256 * np.cos(np.radians(omega))
    dec = np.degrees(np.arcsin(np.sin(np.radians(eps)) * np.sin(np.radians(lam))))
    y = np.tan(np.radians(eps / 2.0)) ** 2
    L0r = np.radians(L0)
    eqt = 4.0 * np.degrees(
        y * np.sin(2 * L0r) - 2 * e * np.sin(Mr) + 4 * e * y * np.sin(Mr) * np.cos(2 * L0r)
        - 0.5 * y * y * np.sin(4 * L0r) - 1.25 * e * e * np.sin(2 * Mr))
    return dec, eqt, lam, eps


def altaz(dec_deg, hour_angle_deg, lat_deg):
    """Altitude and azimuth (deg, azimuth from north through east)."""
    phi = np.radians(lat_deg)
    d = np.radians(dec_deg)
    H = np.radians(hour_angle_deg)
    sin_h = np.sin(phi) * np.sin(d) + np.cos(phi) * np.cos(d) * np.cos(H)
    sin_h = np.clip(sin_h, -1.0, 1.0)
    h = np.arcsin(sin_h)
    az = np.arctan2(-np.sin(H) * np.cos(d),
                    np.cos(phi) * np.sin(d) - np.sin(phi) * np.cos(d) * np.cos(H))
    return np.degrees(h), (np.degrees(az) + 360.0) % 360.0


def direction(alt_deg, az_deg):
    """Unit vector towards the body, in (+X east, +Y up, +Z north)."""
    h = np.radians(alt_deg)
    a = np.radians(az_deg)
    return np.stack([np.cos(h) * np.sin(a), np.sin(h), np.cos(h) * np.cos(a)], -1)


def air_mass(alt_deg):
    """Kasten & Young (1989); large but finite below the horizon."""
    h = np.maximum(alt_deg, -2.0)
    return 1.0 / (np.sin(np.radians(h)) + 0.50572 * (h + 6.07995) ** -1.6364)


def extinction_rgb(am):
    am = np.asarray(am, float)
    t = np.exp(-am[..., None] * TAU_RGB)
    return t


def normalise_colour(c):
    m = np.max(c, axis=-1, keepdims=True)
    return c / np.maximum(m, 1e-9)


def sky_horizontal_lux(alt_deg):
    """Clear-sky diffuse horizontal illuminance, incl. twilight and starlight."""
    a = np.asarray(alt_deg, float)
    lo, hi = TWILIGHT_ALT[0], TWILIGHT_ALT[-1]
    lux = np.exp(np.interp(np.clip(a, lo, hi), TWILIGHT_ALT, np.log(TWILIGHT_LUX)))
    # above 5 deg the clear-sky diffuse grows like sin(h)^0.6 (~13 klx at zenith)
    high = 1.3e4 * np.maximum(np.sin(np.radians(np.maximum(a, 0.0))), 0.0) ** 0.6
    lux = np.where(a > 5.0, np.maximum(lux, high), lux)
    return np.maximum(lux, STARLIGHT_LUX)


# --------------------------------------------------------------------------- #
HORIZON_FADE_DEG = 2.0


def _smooth01(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def state(t_hours, site=SITE):
    """Full lighting state at local clock time `t_hours` in [0, 24).

    Returns a dict of numpy arrays (scalars if `t_hours` is scalar).
    Illuminances are relative to 1.0 == 100,000 lx.
    """
    t = np.asarray(t_hours, float)
    scalar = t.ndim == 0
    t = np.atleast_1d(t)
    y, mo, d = site["date"]
    jd = np.array([julian_day(y, mo, d, float(h) - site["tz_hours"]) for h in t])

    dec, eqt, lam, eps = _sun_dec_eqtime(jd)
    tst = (t * 60.0 + eqt + 4.0 * site["lon_deg"] - 60.0 * site["tz_hours"]) % 1440.0
    ha = tst / 4.0 - 180.0                       # sun hour angle, deg
    s_alt, s_az = altaz(dec, ha, site["lat_deg"])

    # idealised exact full moon: ecliptic longitude + 180 deg
    m_dec = -dec
    m_ha = ((ha + 180.0 + 180.0) % 360.0) - 180.0
    m_alt, m_az = altaz(m_dec, m_ha, site["lat_deg"])

    s_dir = direction(s_alt, s_az)
    m_dir = direction(m_alt, m_az)

    # ---- sun ----
    am_s = air_mass(s_alt)
    dni_w = SOLAR_CONSTANT * np.power(0.7, np.power(np.clip(am_s, 1.0, 40.0), 0.678))
    sun_lux = np.where(s_alt > -0.833, dni_w * LUMINOUS_EFFICACY, 0.0)
    # fade the disc in over its first 2 degrees (hills and low haze round Daejeon; about 11 minutes in winter),
    # so sunrise and sunset have no hard step in the film (was 0.6 degrees, about 3 frames at 60 fps)
    fade = _smooth01((s_alt + 0.833) / HORIZON_FADE_DEG)
    sun_lux = sun_lux * fade
    sun_rgb = normalise_colour(extinction_rgb(np.clip(am_s, 1.0, 40.0)))

    # ---- moon (sunlight reflected by a 0.12-albedo, slightly red surface) ----
    am_m = air_mass(m_alt)
    moon_lux = np.where(m_alt > -0.833,
                        FULL_MOON_NORMAL_LUX
                        * np.exp(-(np.clip(am_m, 1.0, 40.0) - 1.0) * 0.21), 0.0)
    moon_lux = moon_lux * _smooth01((m_alt + 0.833) / HORIZON_FADE_DEG)
    # lunar regolith reddening on top of atmospheric extinction (CCT ~ 4100 K)
    moon_rgb = normalise_colour(extinction_rgb(np.clip(am_m, 1.0, 40.0))
                                * np.array([1.00, 0.93, 0.84]))

    # ---- sky dome ----
    sky_lux = sky_horizontal_lux(s_alt)
    # a clear sky is Rayleigh-blue; near sunrise/sunset it takes the sun's colour
    blue = np.array([0.40, 0.62, 1.00])
    warm = sun_rgb
    mixf = np.clip((8.0 - s_alt) / 14.0, 0.0, 1.0)[..., None]
    sky_rgb = normalise_colour(blue * (1 - mixf) + warm * mixf)
    night = np.clip((-4.0 - s_alt) / 8.0, 0.0, 1.0)[..., None]
    moonlit = np.clip(moon_lux / FULL_MOON_NORMAL_LUX, 0, 1)[..., None]
    night_rgb = np.array([0.42, 0.56, 1.00]) * moonlit + np.array([0.30, 0.38, 0.75]) * (1 - moonlit)
    sky_rgb = normalise_colour(sky_rgb * (1 - night) + night_rgb * night)
    # the moon also brightens the whole sky dome
    sky_lux = sky_lux + 0.22 * moon_lux * np.maximum(np.sin(np.radians(m_alt)), 0.0) * 1.0

    out = {
        "t": t,
        "sun_alt": s_alt, "sun_az": s_az, "sun_dir": s_dir,
        "moon_alt": m_alt, "moon_az": m_az, "moon_dir": m_dir,
        "sun_E": sun_lux / LUX_REF, "moon_E": moon_lux / LUX_REF,
        "sky_E": sky_lux / LUX_REF,
        "sun_rgb": sun_rgb, "moon_rgb": moon_rgb, "sky_rgb": sky_rgb,
        "sun_declination": dec, "equation_of_time_min": eqt,
        "air_mass_sun": am_s,
    }

    # which source actually dominates what reaches the south-facing window
    nwin = np.array([0.0, 0.0, -1.0])        # outward normal of the window
    out["sun_cos_window"] = np.maximum((s_dir * nwin).sum(-1), 0.0)
    out["moon_cos_window"] = np.maximum((m_dir * nwin).sum(-1), 0.0)
    e_sun = out["sun_E"] * out["sun_cos_window"]
    e_moon = out["moon_E"] * out["moon_cos_window"]
    e_sky = out["sky_E"] * 0.5
    stack = np.stack([e_sun, e_moon, e_sky], -1)
    out["dominant"] = np.array(["sun", "moon", "sky"])[np.argmax(stack, -1)]
    out["direct_on_window"] = (e_sun > e_moon) & (e_sun > 0)

    if scalar:
        out = {k: (v[0] if isinstance(v, np.ndarray) and v.shape and v.shape[0] == 1 else v)
               for k, v in out.items()}
    return out


# --------------------------------------------------------------------------- #
E_NOON_REFERENCE = 0.6682      # sun_E * cos_window at local solar noon, equinox
CINEMATIC_GAMMA = 0.85         # 1.0 would erase all contrast between times


def window_incidence(st):
    """Illuminance actually arriving on the outside of the glass (our units)."""
    return (np.asarray(st["sun_E"]) * np.asarray(st["sun_cos_window"])
            + np.asarray(st["moon_E"]) * np.asarray(st["moon_cos_window"])
            + 0.5 * np.asarray(st["sky_E"]))


def cinematic_ev(st):
    """Labelled artistic exposure, in stops ABOVE the fixed exposure.

    The physical model is untouched; this only changes how a render is
    *printed*. Exposure is tied to the light actually reaching the window:

        gain = (E_noon / E(t)) ** CINEMATIC_GAMMA

    normalised so solar noon needs no correction (0 stops). Because the
    exponent is below 1, a physical ratio R still prints as R**(1-gamma):
    the true 3.2e5 : 1 sun-to-full-moon ratio survives as roughly 7 : 1 on
    screen, so night reads as night while remaining visible. Always report
    the stops alongside the image.
    """
    e = np.maximum(window_incidence(st), 1e-9)
    ev = CINEMATIC_GAMMA * np.log2(E_NOON_REFERENCE / e)
    return np.clip(ev, 0.0, 16.0)


def printed_ratio(ev_a, ev_b, e_a, e_b):
    """How a physical illuminance ratio appears after cinematic exposure."""
    return (e_a * 2.0 ** ev_a) / max(e_b * 2.0 ** ev_b, 1e-30)


if __name__ == "__main__":
    print(f"site: {SITE['name']}  lat {SITE['lat_deg']}  date {SITE['date']}  "
          f"window faces {SITE['window_faces']}")
    print(f"{'t':>6} {'sunalt':>7} {'sunaz':>7} {'moonalt':>8} {'moonaz':>7} "
          f"{'sunE':>9} {'moonE':>10} {'skyE':>9} {'cosw':>5} {'dom':>5} {'EVcine':>6}")
    for h in [0, 3, 5, 6, 7, 8, 9, 10, 12, 14, 16, 17, 18, 19, 20, 21, 22]:
        s = state(float(h))
        print(f"{h:6.1f} {float(s['sun_alt']):7.2f} {float(s['sun_az']):7.1f} "
              f"{float(s['moon_alt']):8.2f} {float(s['moon_az']):7.1f} "
              f"{float(s['sun_E']):9.5f} {float(s['moon_E']):10.3e} "
              f"{float(s['sky_E']):9.6f} {float(s['sun_cos_window']):5.2f} "
              f"{str(s['dominant']):>5} {float(cinematic_ev(s)):6.2f}")
