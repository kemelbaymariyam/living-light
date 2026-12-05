"""Render the browser viewer's WebGL2 shader headless (moderngl + EGL) to check it compiles and matches render2.

The shader is the template in viewer2/shader.js, filled from viewer2/scene_data.js the way the page does it;
uniforms follow viewer2/gl.js draw(). GLSL ES 3.00 -> desktop GLSL 3.30 only by the version line.

    python tools/viewer_headless.py OUT_DIR 8.5 12.5 [--date winter]
"""
import json, math, os, re, sys
import numpy as np
import cv2
import moderngl

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "src", "v2"))
import sunsky  # noqa: E402
import render2 as R2  # noqa: E402
from scene2 import Scene2  # noqa: E402


def load_ll():
    t = open(os.path.join(ROOT, "viewer2", "scene_data.js")).read()
    return json.loads(t[t.index("window.LL = ") + len("window.LL = "):].rstrip().rstrip(";"))


def fill(C):
    src = open(os.path.join(ROOT, "viewer2", "shader.js")).read()
    body = src[src.index("return `") + len("return `"):src.rindex("`;")]
    W, TG = C["scene"], C.get("tex_gain") or {}
    F = lambda v: f"{float(v):.5f}"
    GC = C["designs"][0].get("glow_cells") or []
    pre = {"GCN": str(max(len(GC), 1)),
           "GCP": ",".join(f"vec3({F(c[0])},{F(c[1])},{F(c[2])})" for c in GC) or "vec3(0.0)",
           "GCA": ",".join(F(c[3]) for c in GC) or "0.0",
           "GCC": ",".join(f"vec3({F(c[4])},{F(c[5])},{F(c[6])})" for c in GC) or "vec3(0.0)"}
    L = []
    if W.get("candles"):
        L += [[sx * W["candle_x"], W["step_h"] + 1.215, W["candle_z"], W["candle_cd"]] for sx in (-1, 1)]
    if W.get("sconces"):
        for i in range(W["n_pilasters"]):
            zc = W["pilaster_first_z"] + i * W["pilaster_spacing"]
            for sx in (-1, 1):
                L.append([sx * (W["half_width"] - W["pilaster_d"]) - sx * 0.30, W["sconce_y"] + 0.23, zc, W["sconce_cd"]])
    nfl = len(L)
    TI, VF = [], []
    if W.get("votives"):
        for sx in (-1, 1):
            for k in range(3):
                x, y, z = sx * W["votive_x"], 0.78 + 0.16 * k, W["votive_z"] + 0.14 - 0.14 * k
                TI.append([x, y, z]); L.append([x, y + 0.08, z, 5 * W["votive_cd"]])
                VF += [[x + dx, y + 0.075, z] for dx in (-0.26, -0.13, 0.0, 0.13, 0.26)]
    v3 = lambda arr: ",".join("vec3(" + ",".join(F(q) for q in a) + ")" for a in arr) or "vec3(0.0)"
    pre.update({"NL": str(max(len(L), 1)), "NSH": "2" if W.get("candles") else "0", "NFL": str(nfl),
                "LPS": ",".join("vec4(" + ",".join(F(v) for v in l) + ")" for l in L) or "vec4(0.0)",
                "NT": str(max(len(TI), 1)), "NVF": str(max(len(VF), 1)), "TS": v3(TI), "VFS": v3(VF)})

    def ev(expr):
        expr = expr.replace("(C.tex_gain||{}).", "TG.")
        expr = re.sub(r"TG\.(\w+)", r"TG.get('\1')", expr)
        expr = re.sub(r"\bW\.(\w+)", r"W.get('\1')", expr)
        expr = re.sub(r"\bC\.(\w+)", r"C.get('\1')", expr)
        expr = expr.replace("||", " or ")
        expr = expr.replace('"true"', '"true"')
        m = re.match(r"^(.*)\?(.*):(.*)$", expr)
        if m:
            expr = f"({m.group(2)}) if ({m.group(1)}) else ({m.group(3)})"
        return eval(expr, {"W": W, "C": C, "TG": TG})

    def rep(m):
        e = m.group(1)
        if e in pre:
            return pre[e]
        if e.startswith("F(") and e.endswith(")"):
            return F(ev(e[2:-1]))
        if e.startswith("V3(") and e.endswith(")"):
            return "vec3(" + ",".join(F(x) for x in ev(e[3:-1])) + ")"
        return str(ev(e))
    body = re.sub(r"\$\{((?:[^{}]|\{\})*)\}", rep, body)
    return body.replace("#version 300 es", "#version 330")


def main():
    out = sys.argv[1]
    args = sys.argv[2:]
    date = "fullmoon"
    if "--date" in args:
        i = args.index("--date"); date = args[i + 1]; args = args[:i] + args[i + 2:]
    design = None
    if "--design" in args:
        i = args.index("--design"); design = args[i + 1]; args = args[:i] + args[i + 2:]
    times = [float(a) for a in args]
    os.makedirs(out, exist_ok=True)
    C = load_ll()
    d = next((x for x in C["designs"] if x["name"] == design), C["designs"][0])
    v = d.get("variant", "a")
    # as viewer2/gl.js: this design's setting (scene overrides, gains) and its glow cells first
    C["designs"] = [d] + [x for x in C["designs"] if x is not d]
    if v != "a":
        C["scene"] = dict(C["scene"], **C.get("variants", {}).get(v, {}))
        C["tex_gain"] = dict(C.get("tex_gain", {}), **C.get("variant_gains", {}).get(v, {}))
    W = C["scene"]
    fs = fill(C)
    ctx = moderngl.create_standalone_context(backend="egl")
    vs = "#version 330\nvoid main(){ vec2 p=vec2((gl_VertexID<<1)&2, gl_VertexID&2); gl_Position=vec4(p*2.0-1.0,0.0,1.0);}"
    prog = ctx.program(vertex_shader=vs, fragment_shader=fs)
    vao = ctx.vertex_array(prog, [])
    w, h = 1280, 720
    fbo = ctx.simple_framebuffer((w, h), components=4)
    vdir = os.path.join(ROOT, "viewer2")

    def tex(name, unit, mip):
        own = os.path.join(vdir, v, name)
        im = cv2.imread(own if v != "a" and os.path.exists(own) else os.path.join(vdir, name), cv2.IMREAD_UNCHANGED)
        im = cv2.cvtColor(im, cv2.COLOR_BGRA2RGBA if im.shape[2] == 4 else cv2.COLOR_BGR2RGBA)
        t = ctx.texture((im.shape[1], im.shape[0]), 4, im.tobytes())
        if mip:
            t.build_mipmaps(); t.filter = (moderngl.LINEAR_MIPMAP_LINEAR, moderngl.LINEAR); t.anisotropy = 8.0
        t.repeat_x = t.repeat_y = False
        t.use(unit)
        return t
    keep = [tex(d["texture"], 0, True), tex(d["surface"], 1, True), tex("tex_fresco.jpg", 2, True),
            tex("tex_floor.jpg", 3, True), tex("tex_vault.jpg", 4, True), tex("tex_stone.jpg", 5, True),
            tex("tex_bronze.jpg", 6, True), tex("tex_altar_frontal.jpg", 7, True), tex("tex_altar_linen.jpg", 8, True),
            tex("tex_carpet.jpg" if os.path.exists(os.path.join(vdir, v, "tex_carpet.jpg")) else "tex_floor.jpg", 9, True)]
    site = dict(sunsky.SITE)
    site["date"] = {dd["key"]: tuple(dd["date"]) for dd in C["dates"]}[date]
    cam = W["camera"]
    e = np.array(cam["eye"], float); f = np.array(cam["target"], float) - e; f /= np.linalg.norm(f)
    r = np.cross(f, cam["up"]); r /= np.linalg.norm(r); up = np.cross(r, f)
    tanx = math.tan(math.radians(cam["fov_h_deg"]) / 2)

    def U(n, v):
        if n in prog:
            prog[n].value = v
    for n, unit in (("uGlass", 0), ("uSurf", 1), ("uWallTex", 2), ("uFloorTex", 3), ("uVaultTex", 4),
                    ("uStoneTex", 5), ("uBronzeTex", 6), ("uFrontalTex", 7), ("uLinenTex", 8), ("uCarpetTex", 9)):
        U(n, unit)
    sm = lambda a, b, x: (lambda q: q * q * (3 - 2 * q))(min(max((x - a) / (b - a), 0), 1))
    for t in times:
        st = sunsky.state(t, site)
        sc_ = __import__("scene2").for_design(d["name"])
        evs = R2.cinematic_ev(st, sc_)
        U("uCandleOn", R2.candles_on(t))
        U("uRes", (w, h)); U("uEye", tuple(e)); U("uFwd", tuple(f)); U("uRight", tuple(r)); U("uUp", tuple(up))
        U("uTanX", tanx); U("uTanY", tanx * h / w)
        for k, n in (("sun_dir", "uSunDir"), ("moon_dir", "uMoonDir"), ("sun_rgb", "uSunRGB"),
                     ("moon_rgb", "uMoonRGB"), ("sky_rgb", "uSkyRGB")):
            U(n, tuple(float(x) for x in np.asarray(st[k]).ravel()[:3]))
        U("uSunE", float(st["sun_E"])); U("uMoonE", float(st["moon_E"])); U("uSkyE", float(st["sky_E"]))
        U("uSunAlt", float(st["sun_alt"]))
        U("uExposure", C["exposure_fixed"] * 2 ** evs); U("uAmbK", d["ambient_calibration"]); U("uMoonOn", 1.0)
        U("uGlassScatter", 1.0); U("uMeanTau", tuple(d["mean_tau_rgb"]))
        U("uMarchSteps", 110); U("uShadowSteps", 30); U("uBeamSamples", 12); U("uAreaN", 10)
        U("uShaftSteps", 64)
        hz = 0.026 + 0.16 * (1 - sm(-2, 24, float(st["sun_alt"]))); U("uTime", float(t)); U("uHazeSun", hz); U("uHazeMoon", hz); U("uNight", 0.9 * sm(-2, -12, float(st["sun_alt"])))
        fbo.use(); fbo.clear(0, 0, 0, 1)
        vao.render(moderngl.TRIANGLES, vertices=3)
        img = np.frombuffer(fbo.read(components=3), np.uint8).reshape(h, w, 3)[::-1]
        cv2.imwrite(os.path.join(out, f"viewer_{d['name']}_{date}_t{t:05.2f}.png".replace(".", "p", 1)),
                    cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        print("t", t, "mean", round(float(img.mean()), 1))


if __name__ == "__main__":
    main()
