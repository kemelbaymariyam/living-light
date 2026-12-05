// Living Light v2 - WebGL2 plumbing.
(function () {
  const VERT = `#version 300 es
void main(){ vec2 p=vec2((gl_VertexID<<1)&2, gl_VertexID&2);
             gl_Position=vec4(p*2.0-1.0,0.0,1.0); }`;
  function compile(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) {
      const log = gl.getShaderInfoLog(s);
      const m = /ERROR: \d+:(\d+)/.exec(log);
      let ctx = "";
      if (m) {
        const ls = src.split("\n"), n = +m[1];
        ctx = "\n" + ls.slice(Math.max(0, n - 4), n + 3)
          .map((l, i) => (Math.max(1, n - 3) + i) + ": " + l).join("\n");
      }
      throw new Error(log + ctx);
    }
    return s;
  }
  const cross = (a, b) => [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  const norm = a => { const n = Math.hypot(...a); return a.map(v => v / n); };

  class Renderer {
    constructor(canvas) {
      const gl = canvas.getContext("webgl2", { antialias: false, alpha: false,
                                               preserveDrawingBuffer: true });
      if (!gl) throw new Error("WebGL2 is not available in this browser.");
      this.gl = gl; this.canvas = canvas;
      // one program per chapel setting ("a", and each entry of LL.variants): the same room with its own
      // furnishings and the window it belongs to (that design's glow cells go first)
      const LL = window.LL;
      const NAMES = ["uRes","uEye","uFwd","uRight","uUp","uTanX","uTanY","uSunDir",
                       "uMoonDir","uSunRGB","uMoonRGB","uSkyRGB","uSunE","uMoonE",
                       "uSkyE","uSunAlt","uExposure","uAmbK","uMoonOn","uGlassScatter",
                       "uMeanTau","uGlass","uSurf","uWallTex","uFloorTex","uVaultTex","uStoneTex","uBronzeTex","uFrontalTex","uLinenTex","uCarpetTex","uShadowSteps","uMarchSteps",
                       "uBeamSamples","uAreaN","uShaftSteps","uHazeSun","uHazeMoon","uNight","uCandleOn","uTime"];
      this.progs = {};
      for (const v of ["a"].concat(Object.keys(LL.variants || {}))) {
        const d = LL.designs.find(x => (x.variant || "a") === v) || LL.designs[0];
        const C = Object.assign({}, LL, { designs: [d].concat(LL.designs.filter(x => x !== d)),
                                          scene: Object.assign({}, LL.scene, v === "a" ? {} : LL.variants[v]),
                                          tex_gain: Object.assign({}, LL.tex_gain, (LL.variant_gains || {})[v] || {}) });
        const prog = gl.createProgram();
        gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
        gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, window.LLShader(C)));
        gl.linkProgram(prog);
        if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
          throw new Error(gl.getProgramInfoLog(prog));
        const u = {};
        for (const n of NAMES) u[n] = gl.getUniformLocation(prog, n);
        this.progs[v] = { prog, u };
      }
      this.prog = this.progs.a.prog; this.u = this.progs.a.u;
      gl.useProgram(this.prog);
      this.vao = gl.createVertexArray();
      const cam = window.LL.scene.camera;
      const e = cam.eye, f = norm([cam.target[0]-e[0], cam.target[1]-e[1], cam.target[2]-e[2]]);
      const r = norm(cross(f, cam.up));
      this.cam = { e, f, r, up: cross(r, f), tanx: Math.tan(cam.fov_h_deg*Math.PI/360) };
      this.tex = {};
    }
    // a texture that may not exist (a setting's own paintings): resolves to null instead of failing the page
    loadOptional(name, url, mip) { return this.loadTexture(name, url, mip).catch(() => null); }
    loadTexture(name, url, mip) {
      const gl = this.gl;
      return new Promise((res, rej) => {
        const img = new Image();
        img.onload = () => {
          const t = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, t);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
          // painted chapel textures are mip-mapped (and anisotropically filtered where the GPU allows):
          // walls seen at a grazing angle would otherwise alias into streaks
          if (mip) {
            gl.generateMipmap(gl.TEXTURE_2D);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
            const an = gl.getExtension("EXT_texture_filter_anisotropic");
            if (an) gl.texParameterf(gl.TEXTURE_2D, an.TEXTURE_MAX_ANISOTROPY_EXT,
                                     Math.min(8, gl.getParameter(an.MAX_TEXTURE_MAX_ANISOTROPY_EXT)));
          } else {
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          }
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          this.tex[name] = t; res(t);
        };
        img.onerror = () => rej(new Error("could not load " + url));
        img.src = url;
      });
    }
    draw(st, o) {
      const v = (o.variant && this.progs[o.variant]) ? o.variant : "a";
      const P = this.progs[v];
      const gl = this.gl, u = P.u, c = this.cam;
      const T = n => (v !== "a" && this.tex[n + "_" + v]) || this.tex[n];     // the setting's own painting
      const w = Math.max(16, Math.round(this.canvas.clientWidth * o.scale));
      const h = Math.max(16, Math.round(this.canvas.clientHeight * o.scale));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w; this.canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      gl.useProgram(P.prog); gl.bindVertexArray(this.vao);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex[o.design]);
      gl.uniform1i(u.uGlass, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.tex[o.design + "_s"]);
      gl.uniform1i(u.uSurf, 1);
      gl.activeTexture(gl.TEXTURE2); gl.bindTexture(gl.TEXTURE_2D, T("chapel_wall"));
      gl.uniform1i(u.uWallTex, 2);
      gl.activeTexture(gl.TEXTURE3); gl.bindTexture(gl.TEXTURE_2D, this.tex["chapel_floor"]);
      gl.uniform1i(u.uFloorTex, 3);
      gl.activeTexture(gl.TEXTURE4); gl.bindTexture(gl.TEXTURE_2D, T("chapel_vault"));
      gl.uniform1i(u.uVaultTex, 4);
      gl.activeTexture(gl.TEXTURE5); gl.bindTexture(gl.TEXTURE_2D, this.tex["chapel_stone"]);
      gl.uniform1i(u.uStoneTex, 5);
      gl.activeTexture(gl.TEXTURE6); gl.bindTexture(gl.TEXTURE_2D, this.tex["bronze"]);
      gl.uniform1i(u.uBronzeTex, 6);
      gl.activeTexture(gl.TEXTURE7); gl.bindTexture(gl.TEXTURE_2D, T("altar_frontal"));
      gl.uniform1i(u.uFrontalTex, 7);
      gl.activeTexture(gl.TEXTURE8); gl.bindTexture(gl.TEXTURE_2D, this.tex["altar_linen"]);
      gl.uniform1i(u.uLinenTex, 8);
      gl.activeTexture(gl.TEXTURE9); gl.bindTexture(gl.TEXTURE_2D, T("carpet") || this.tex["chapel_floor"]);
      gl.uniform1i(u.uCarpetTex, 9);
      gl.uniform2f(u.uRes, w, h);
      gl.uniform3fv(u.uEye, c.e); gl.uniform3fv(u.uFwd, c.f);
      gl.uniform3fv(u.uRight, c.r); gl.uniform3fv(u.uUp, c.up);
      gl.uniform1f(u.uTanX, c.tanx); gl.uniform1f(u.uTanY, c.tanx * h / w);
      gl.uniform3fv(u.uSunDir, st.sun_dir); gl.uniform3fv(u.uMoonDir, st.moon_dir);
      gl.uniform3fv(u.uSunRGB, st.sun_rgb); gl.uniform3fv(u.uMoonRGB, st.moon_rgb);
      gl.uniform3fv(u.uSkyRGB, st.sky_rgb);
      gl.uniform1f(u.uSunE, st.sun_E); gl.uniform1f(u.uMoonE, st.moon_E);
      gl.uniform1f(u.uSkyE, st.sky_E); gl.uniform1f(u.uSunAlt, st.sun_alt);
      gl.uniform1f(u.uExposure, o.exposure); gl.uniform1f(u.uAmbK, o.ambK);
      gl.uniform1f(u.uMoonOn, o.moonOn ? 1 : 0);
      gl.uniform1f(u.uGlassScatter, o.glassScatter);
      gl.uniform3fv(u.uMeanTau, o.meanTau);
      gl.uniform1i(u.uShadowSteps, o.shadowSteps);
      gl.uniform1i(u.uMarchSteps, o.marchSteps);
      gl.uniform1i(u.uBeamSamples, o.beamSamples);
      gl.uniform1i(u.uAreaN, o.areaN);
      // haze for the light shafts (render2.haze_k): thicker at sunrise / sunset, night mist for the moonbeam
      const sm = (a, b, x) => { const q = Math.min(Math.max((x - a) / (b - a), 0), 1); return q * q * (3 - 2 * q); };
      gl.uniform1i(u.uShaftSteps, o.shaftSteps === undefined ? 40 : o.shaftSteps);
      // dust (same at every hour) + candle smoke from dusk to after dawn (render2.haze_k); night vision as the
      // sun sinks (render2.night_weight)
      const haze = 0.026 + 0.16 * (1 - sm(-2, 24, st.sun_alt));
      gl.uniform1f(u.uHazeSun, haze);
      gl.uniform1f(u.uHazeMoon, haze);
      gl.uniform1f(u.uNight, 0.9 * sm(-2, -12, st.sun_alt));
      gl.uniform1f(u.uCandleOn, o.candleOn || 0);
      gl.uniform1f(u.uTime, st.t);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.finish();
    }
  }
  window.LLRenderer = Renderer;
})();
