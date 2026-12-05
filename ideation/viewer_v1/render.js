// Living Light - WebGL2 re-implementation of src/render.py.
// Same ray/box intersection, same double-aperture reveal test, same glass
// transmittance lookup, same window-as-area-light and the same tone map.
// The one departure is interior interreflection: the offline renderer runs a
// 4-bounce patch radiosity, which the shader replaces by the classical
// average-interreflection formula scaled by a constant fitted offline
// (see src/export_viewer_data.py). Mean deviation ~13%.
(function () {
  const VERT = `#version 300 es
  void main(){
    vec2 p = vec2((gl_VertexID<<1)&2, gl_VertexID&2);
    gl_Position = vec4(p*2.0-1.0, 0.0, 1.0);
  }`;

  function frag(C) {
    return `#version 300 es
precision highp float;
out vec4 fragColor;

uniform vec2  uRes;
uniform vec3  uEye, uFwd, uRight, uUp;
uniform float uTanX, uTanY;
uniform vec3  uSunDir, uMoonDir, uSunRGB, uMoonRGB, uSkyRGB;
uniform float uSunE, uMoonE, uSkyE;
uniform float uExposure, uAmbK, uMoonOn;
uniform vec3  uMeanTau;
uniform sampler2D uGlass;
uniform int   uShadow, uArea;

const float X0=${C.x0.toFixed(4)}, X1=${C.x1.toFixed(4)};
const float Y0=${C.y0.toFixed(4)}, Y1=${C.y1.toFixed(4)};
const float Z0=${C.z0.toFixed(4)}, Z1=${C.z1.toFixed(4)};
const float WT=${C.wall_thickness.toFixed(4)};
const float WX0=${C.wx0.toFixed(4)}, WX1=${C.wx1.toFixed(4)};
const float WY0=${C.wy0.toFixed(4)}, WY1=${C.wy1.toFixed(4)};
const float DIFFUSE_FRAC=${C.glass_diffuse_frac.toFixed(4)};
const float SCATTER=${C.glass_scatter_rad.toFixed(5)};
const float SUN_R=${C.sun_angular_radius.toFixed(6)};
const float MOON_R=${C.moon_angular_radius.toFixed(6)};
const float GLOSS=${C.floor_gloss.toFixed(4)};
const float GLOSS_R=${C.floor_gloss_rough.toFixed(4)};
const float GLOSS_A=${C.floor_gloss_aniso.toFixed(4)};
const int   GLOSS_N=${C.floor_gloss_taps};
const float GLOSS_AL=${C.floor_gloss_alpha.toFixed(4)};
const vec3  ALB_FLOOR=vec3(${C.albedo_floor.map(v=>v.toFixed(4)).join(",")});
const vec3  ALB_WALL=vec3(${C.albedo_wall.map(v=>v.toFixed(4)).join(",")});
const vec3  ALB_CEIL=vec3(${C.albedo_ceiling.map(v=>v.toFixed(4)).join(",")});
const float AREA_WIN=${C.area_window.toFixed(4)};
const float AREA_TOT=${C.area_total.toFixed(4)};
const float RHO=${C.rho_avg.toFixed(4)};
const float PI=3.14159265359;
const float GOLDEN=2.39996323;

vec3 srgbToLinear(vec3 c){
  return mix(c/12.92, pow((c+0.055)/1.055, vec3(2.4)), step(vec3(0.04045), c));
}
vec3 linearToSrgb(vec3 c){
  c = clamp(c, 0.0, 1.0);
  return mix(c*12.92, 1.055*pow(c, vec3(1.0/2.4))-0.055, step(vec3(0.0031308), c));
}
vec2 winUV(vec3 p){ return vec2((p.x-WX0)/(WX1-WX0), (p.y-WY0)/(WY1-WY0)); }

// rgb = linear transmittance (lead already multiplied in), a = aperture openness
vec4 glassAt(vec2 uv){
  if (uv.x<0.0||uv.x>1.0||uv.y<0.0||uv.y>1.0) return vec4(0.0);
  vec4 t = texture(uGlass, vec2(uv.x, 1.0-uv.y));
  return vec4(srgbToLinear(t.rgb), t.a);
}

// nearest exit of the room box for a ray starting inside; face id in .w
vec4 boxExit(vec3 o, vec3 d){
  float best=1e9; float face=5.0;
  if (abs(d.y)>1e-7){ float t=((d.y<0.0?Y0:Y1)-o.y)/d.y; if(t>0.0&&t<best){best=t;face=d.y<0.0?0.0:1.0;} }
  if (abs(d.x)>1e-7){ float t=((d.x<0.0?X0:X1)-o.x)/d.x; if(t>0.0&&t<best){best=t;face=d.x<0.0?2.0:3.0;} }
  if (abs(d.z)>1e-7){ float t=((d.z<0.0?Z0:Z1)-o.z)/d.z; if(t>0.0&&t<best){best=t;face=d.z<0.0?4.0:5.0;} }
  return vec4(o+best*d, face);
}
vec3 faceNormal(float f){
  if(f<0.5) return vec3(0,1,0);
  if(f<1.5) return vec3(0,-1,0);
  if(f<2.5) return vec3(1,0,0);
  if(f<3.5) return vec3(-1,0,0);
  if(f<4.5) return vec3(0,0,1);
  return vec3(0,0,-1);
}

// Direct beam: trace back to the window, clear BOTH faces of the stone reveal,
// and pick up the colour of whichever glass cell the ray crossed.
vec3 beam(vec3 P, vec3 N, vec3 Ldir, vec3 Lrgb, float LE, float angR){
  if (LE<=0.0 || Ldir.z>=0.0) return vec3(0.0);
  float cosN = max(dot(N,Ldir), 0.0);
  if (cosN<=0.0) return vec3(0.0);
  float cone = sqrt(angR*angR + SCATTER*SCATTER);
  vec3 up = abs(Ldir.y)>0.9 ? vec3(1,0,0) : vec3(0,1,0);
  vec3 t1 = normalize(cross(Ldir, up));
  vec3 t2 = cross(Ldir, t1);
  vec3 acc = vec3(0.0);
  for (int k=0;k<32;k++){
    if (k>=uShadow) break;
    float r = sqrt((float(k)+0.5)/float(uShadow))*cone;
    float a = GOLDEN*float(k);
    vec3 d = normalize(Ldir + t1*(r*cos(a)) + t2*(r*sin(a)));
    float sIn = (Z0-P.z)/d.z;
    if (sIn<=0.0) continue;
    vec4 gi = glassAt(winUV(P + sIn*d));
    float ao = glassAt(winUV(P + ((Z0-WT)-P.z)/d.z*d)).a;
    acc += gi.rgb*ao;
  }
  return acc/float(uShadow) * LE * (1.0-DIFFUSE_FRAC) * Lrgb * cosN;
}

// The glass as a diffuse area emitter (sky + the scattered part of the beam).
vec3 areaLight(vec3 P, vec3 N, vec3 ext){
  if (max(ext.r,max(ext.g,ext.b))<=0.0) return vec3(0.0);
  int n = int(sqrt(float(uArea)));
  float dA = (WX1-WX0)*(WY1-WY0)/float(n*n);
  vec3 acc = vec3(0.0);
  for (int j=0;j<12;j++){
    if (j>=n) break;
    for (int i=0;i<12;i++){
      if (i>=n) break;
      vec2 uv = (vec2(float(i),float(j))+0.5)/float(n);
      vec3 Q = vec3(WX0+uv.x*(WX1-WX0), WY0+uv.y*(WY1-WY0), Z0);
      vec3 W = Q-P;
      float r2 = max(dot(W,W), 1e-6);
      vec3 wd = W*inversesqrt(r2);
      float ci = max(dot(wd,N),0.0), cj = max(-wd.z,0.0);
      if (ci<=0.0||cj<=0.0) continue;
      acc += glassAt(uv).rgb * (ci*cj/r2) * dA / PI;
    }
  }
  return acc*ext;
}

vec3 albedoAt(float f, vec3 P){
  vec3 a = f<0.5 ? ALB_FLOOR : (f<1.5 ? ALB_CEIL : ALB_WALL);
  if (f<0.5){
    vec2 g = fract(P.xz/0.85);
    float joint = (g.x<0.035||g.x>0.965||g.y<0.035||g.y>0.965) ? 1.0 : 0.0;
    float mot = 0.88+0.12*sin(P.x*2.7)*cos(P.z*3.1);
    a *= mot*(1.0-0.45*joint);
  } else if (f>=2.0){
    float b = fract(P.y/0.62);
    a *= 1.0 - 0.22*((b<0.03||b>0.97)?1.0:0.0);
  }
  return a;
}

vec3 tonemap(vec3 x){
  x = max(x,0.0);
  const float a=2.51,b=0.03,c=2.43,d=0.59,e=0.14;
  return clamp((x*(a*x+b))/(x*(c*x+d)+e), 0.0, 1.0);
}

void main(){
  vec2 uv = (gl_FragCoord.xy/uRes)*2.0-1.0;
  vec3 D = normalize(uFwd + uRight*(uv.x*uTanX) + uUp*(uv.y*uTanY));
  vec4 hit = boxExit(uEye, D);
  vec3 P = hit.xyz; float face = hit.w;
  vec3 N = faceNormal(face);

  float moonE = uMoonE*uMoonOn;

  // exterior illuminance arriving on the glass
  vec3 ext = vec3(0.0);
  if (uSunE>0.0 && uSunDir.z<0.0) ext += uSunE*(-uSunDir.z)*DIFFUSE_FRAC*uSunRGB;
  if (moonE>0.0 && uMoonDir.z<0.0) ext += moonE*(-uMoonDir.z)*DIFFUSE_FRAC*uMoonRGB;
  ext += uSkyE*0.5*uSkyRGB;

  vec3 extFull = vec3(0.0);
  if (uSunE>0.0 && uSunDir.z<0.0) extFull += uSunE*(-uSunDir.z)*uSunRGB;
  if (moonE>0.0 && uMoonDir.z<0.0) extFull += moonE*(-uMoonDir.z)*uMoonRGB;
  extFull += uSkyE*0.5*uSkyRGB;

  // looking straight at the glass?
  vec2 wuv = winUV(P);
  vec4 gh = glassAt(wuv);
  bool isGlass = (face>3.5 && face<4.5) && gh.a>0.5 && max(gh.r,max(gh.g,gh.b))>1e-5;

  vec3 radiance;
  if (isGlass){
    radiance = gh.rgb*extFull/PI;
  } else {
    vec3 E = beam(P,N,uSunDir,uSunRGB,uSunE,SUN_R)
           + beam(P,N,uMoonDir,uMoonRGB,moonE,MOON_R)
           + areaLight(P,N,ext);
    float fluxIn = (uSunE*max(-uSunDir.z,0.0) + moonE*max(-uMoonDir.z,0.0)
                   + 0.5*uSkyE) * AREA_WIN * ((uMeanTau.r+uMeanTau.g+uMeanTau.b)/3.0);
    vec3 tint = uMeanTau/max(max(uMeanTau.r,max(uMeanTau.g,uMeanTau.b)),1e-6);
    vec3 amb = tint * (uAmbK * fluxIn * (RHO/(1.0-RHO)) / AREA_TOT);
    radiance = albedoAt(face,P)*(E+amb)/PI;

    if (face<0.5){                       // Fresnel-weighted polished flagstones
      vec3 R = vec3(D.x,-D.y,D.z);
      if (R.z<-1e-6){
        float tz = (Z0-P.z)/R.z;
        if (tz>0.0){
          vec2 q = winUV(P+tz*R);
          {   // no hard aperture test: the blurred tau lookup is already zero
              // outside the opening, which is what softens the silhouette
            float cosv = clamp(-D.y,0.0,1.0);
            float F = 0.04+0.96*pow(1.0-cosv,5.0);
            float a2 = GLOSS_AL*GLOSS_AL;           // Smith GGX masking
            F *= clamp(2.0*cosv/max(cosv+sqrt(a2+(1.0-a2)*cosv*cosv),1e-6),0.0,1.0);
            float blur = GLOSS_R*tz;
            vec3 s = vec3(0.0); float wsum = 0.0;
            for(int k=0;k<32;k++){
              if (k>=GLOSS_N) break;
              float rr=sqrt((float(k)+0.5)/float(GLOSS_N)), a=GOLDEN*float(k);
              float w = exp(-2.0*rr*rr);
              s += w*glassAt(q+vec2(rr*cos(a)*blur/(WX1-WX0),
                                    rr*sin(a)*blur*GLOSS_A/(WY1-WY0))).rgb;
              wsum += w;
            }
            float ks = GLOSS*F;
            radiance = radiance*(1.0-ks) + (s/wsum)*extFull*ks;
          }
        }
      }
    }
  }
  fragColor = vec4(linearToSrgb(tonemap(radiance*uExposure)), 1.0);
}`;
  }

  function compile(gl, type, src) {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS))
      throw new Error(gl.getShaderInfoLog(s) + "\n" + src.split("\n")
        .map((l, i) => (i + 1) + ": " + l).join("\n"));
    return s;
  }

  function cross(a, b) {
    return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]];
  }
  function norm(a) {
    const n = Math.hypot(a[0], a[1], a[2]); return [a[0]/n, a[1]/n, a[2]/n];
  }

  class Renderer {
    constructor(canvas) {
      const gl = canvas.getContext("webgl2", { antialias: false, alpha: false,
                                               preserveDrawingBuffer: true });
      if (!gl) throw new Error("WebGL2 is not available in this browser.");
      this.gl = gl; this.canvas = canvas;
      const L = window.LL, sc = L.scene;
      const C = Object.assign({}, sc, {
        wx0: sc.window_rect[0], wy0: sc.window_rect[1],
        wx1: sc.window_rect[2], wy1: sc.window_rect[3],
        area_window: L.area_window, area_total: L.area_total, rho_avg: L.rho_avg,
      });
      const prog = gl.createProgram();
      gl.attachShader(prog, compile(gl, gl.VERTEX_SHADER, VERT));
      gl.attachShader(prog, compile(gl, gl.FRAGMENT_SHADER, frag(C)));
      gl.linkProgram(prog);
      if (!gl.getProgramParameter(prog, gl.LINK_STATUS))
        throw new Error(gl.getProgramInfoLog(prog));
      this.prog = prog;
      gl.useProgram(prog);
      this.u = {};
      for (const n of ["uRes","uEye","uFwd","uRight","uUp","uTanX","uTanY",
                       "uSunDir","uMoonDir","uSunRGB","uMoonRGB","uSkyRGB",
                       "uSunE","uMoonE","uSkyE","uExposure","uAmbK","uMoonOn",
                       "uMeanTau","uGlass","uShadow","uArea"])
        this.u[n] = gl.getUniformLocation(prog, n);
      this.vao = gl.createVertexArray();

      const cam = sc.camera;
      const e = cam.eye, t = cam.target;
      const f = norm([t[0]-e[0], t[1]-e[1], t[2]-e[2]]);
      const r = norm(cross(f, cam.up));
      const up = cross(r, f);
      this.cam = { e, f, r, up,
        tanx: Math.tan(cam.fov_h_deg*Math.PI/360) };
      this.textures = {};
    }

    loadTexture(name, url) {
      const gl = this.gl;
      return new Promise((res, rej) => {
        const img = new Image();
        img.onload = () => {
          const tex = gl.createTexture();
          gl.bindTexture(gl.TEXTURE_2D, tex);
          gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, false);
          gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, img);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
          gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
          this.textures[name] = tex; res(tex);
        };
        img.onerror = () => rej(new Error("could not load " + url));
        img.src = url;
      });
    }

    draw(st, opts) {
      const gl = this.gl, u = this.u, c = this.cam;
      const scale = opts.scale || 1;
      const w = Math.max(16, Math.round(this.canvas.clientWidth * scale));
      const h = Math.max(16, Math.round(this.canvas.clientHeight * scale));
      if (this.canvas.width !== w || this.canvas.height !== h) {
        this.canvas.width = w; this.canvas.height = h;
      }
      gl.viewport(0, 0, w, h);
      gl.useProgram(this.prog);
      gl.bindVertexArray(this.vao);
      gl.activeTexture(gl.TEXTURE0);
      gl.bindTexture(gl.TEXTURE_2D, this.textures[opts.design]);
      gl.uniform1i(u.uGlass, 0);
      gl.uniform2f(u.uRes, w, h);
      gl.uniform3fv(u.uEye, c.e); gl.uniform3fv(u.uFwd, c.f);
      gl.uniform3fv(u.uRight, c.r); gl.uniform3fv(u.uUp, c.up);
      gl.uniform1f(u.uTanX, c.tanx);
      gl.uniform1f(u.uTanY, c.tanx * h / w);
      gl.uniform3fv(u.uSunDir, st.sun_dir); gl.uniform3fv(u.uMoonDir, st.moon_dir);
      gl.uniform3fv(u.uSunRGB, st.sun_rgb); gl.uniform3fv(u.uMoonRGB, st.moon_rgb);
      gl.uniform3fv(u.uSkyRGB, st.sky_rgb);
      gl.uniform1f(u.uSunE, st.sun_E); gl.uniform1f(u.uMoonE, st.moon_E);
      gl.uniform1f(u.uSkyE, st.sky_E);
      gl.uniform1f(u.uExposure, opts.exposure);
      gl.uniform1f(u.uAmbK, opts.ambK);
      gl.uniform1f(u.uMoonOn, opts.moonOn ? 1 : 0);
      gl.uniform3fv(u.uMeanTau, opts.meanTau);
      gl.uniform1i(u.uShadow, opts.shadow);
      gl.uniform1i(u.uArea, opts.area);
      gl.drawArrays(gl.TRIANGLES, 0, 3);
    }
  }

  window.LLRenderer = Renderer;
})();
