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
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
      gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, window.LLShader(window.LL)));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
        throw new Error(gl.getProgramInfoLog(prog));
      this.prog = prog; gl.useProgram(prog);
      this.u = {};
      for (const n of ["uRes","uEye","uFwd","uRight","uUp","uTanX","uTanY","uSunDir",
                       "uMoonDir","uSunRGB","uMoonRGB","uSkyRGB","uSunE","uMoonE",
                       "uSkyE","uSunAlt","uExposure","uAmbK","uMoonOn","uGlassScatter",
                       "uMeanTau","uGlass","uSurf","uShadowSteps","uMarchSteps",
                       "uBeamSamples","uAreaN"])
        this.u[n] = gl.getUniformLocation(prog, n);
      this.vao = gl.createVertexArray();
      const cam = window.LL.scene.camera;
      const e = cam.eye, f = norm([cam.target[0]-e[0], cam.target[1]-e[1], cam.target[2]-e[2]]);
      const r = norm(cross(f, cam.up));
      this.cam = { e, f, r, up: cross(r, f), tanx: Math.tan(cam.fov_h_deg*Math.PI/360) };
      this.tex = {};
    }
    loadTexture(name, url) {
      const gl = this.gl;
      return new Promise((res, rej) => {
        const img = new Image();
        img.onload = () => {
          const t = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, t);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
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
      const gl = this.gl, u = this.u, c = this.cam;
      const w = Math.max(16, Math.round(this.canvas.clientWidth * o.scale));
      const h = Math.max(16, Math.round(this.canvas.clientHeight * o.scale));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w; this.canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      gl.useProgram(this.prog); gl.bindVertexArray(this.vao);
      gl.activeTexture(gl.TEXTURE0); gl.bindTexture(gl.TEXTURE_2D, this.tex[o.design]);
      gl.uniform1i(u.uGlass, 0);
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_2D, this.tex[o.design + "_s"]);
      gl.uniform1i(u.uSurf, 1);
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
      gl.drawArrays(gl.TRIANGLES, 0, 3);
      gl.finish();
    }
  }
  window.LLRenderer = Renderer;
})();
