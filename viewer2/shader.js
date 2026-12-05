// Living Light v2 - WebGL2 fragment shader.
// Mirrors src/v2/sdf2.py and src/v2/render2.py. Every constant comes from
// scene_data.js, which src/v2/export2.py generates from scene2.py.
window.LLShader = function (C) {
  const W = C.scene, cam = W.camera;
  const F = v => Number(v).toFixed(5);
  const GC = (C.designs[0].glow_cells || []);
  const GCN = Math.max(GC.length, 1);
  // every candle flame (mirrors sdf2.light_points): the two on the step first (they cast shadows here), then the
  // pilaster sconces; xyz = position, w = luminous intensity (cd)
  const LIGHTS = [];
  if (W.candles) for (const sx of [-1, 1]) LIGHTS.push([sx * W.candle_x, W.step_h + 1.215, W.candle_z, W.candle_cd]);
  if (W.sconces) for (let i = 0; i < W.n_pilasters; i++) {
    const zc = W.pilaster_first_z + i * W.pilaster_spacing;
    for (const sx of [-1, 1]) LIGHTS.push([sx * (W.half_width - W.pilaster_d) - sx * 0.30, W.sconce_y + 0.23, zc, W.sconce_cd]);
  }
  const NFL = LIGHTS.length;               // real flames (step candles + sconces); votive tiers below are lumped
  // setting b: two votive stands, three tiers each, five small candles per tier (mirrors sdf2.votive_*)
  const TIERS = [], VFL = [];
  if (W.votives) for (const sx of [-1, 1]) for (let k = 0; k < 3; k++) {
    const x = sx * W.votive_x, y = 0.78 + 0.16 * k, z = W.votive_z + 0.14 - 0.14 * k;
    TIERS.push([x, y, z]);
    LIGHTS.push([x, y + 0.08, z, 5 * W.votive_cd]);
    for (const dx of [-0.26, -0.13, 0.0, 0.13, 0.26]) VFL.push([x + dx, y + 0.075, z]);
  }
  const NT = Math.max(TIERS.length, 1), NVF = Math.max(VFL.length, 1);
  const TS = TIERS.length ? TIERS.map(t => "vec3(" + t.map(F).join(",") + ")").join(",") : "vec3(0.0)";
  const VFS = VFL.length ? VFL.map(t => "vec3(" + t.map(F).join(",") + ")").join(",") : "vec3(0.0)";
  const NL = Math.max(LIGHTS.length, 1);
  const LPS = LIGHTS.length ? LIGHTS.map(l => "vec4(" + l.map(F).join(",") + ")").join(",") : "vec4(0.0)";
  const NSH = W.candles ? 2 : 0;
  const GCP = GC.length ? GC.map(c => "vec3(" + F(c[0]) + "," + F(c[1]) + "," + F(c[2]) + ")").join(",") : "vec3(0.0)";
  const GCA = GC.length ? GC.map(c => F(c[3])).join(",") : "0.0";
  const GCC = GC.length ? GC.map(c => "vec3(" + F(c[4]) + "," + F(c[5]) + "," + F(c[6]) + ")").join(",") : "vec3(0.0)";
  const V3 = a => `vec3(${a.map(F).join(",")})`;
  return `#version 300 es
precision highp float;
out vec4 fragColor;

uniform vec2  uRes;
uniform vec3  uEye, uFwd, uRight, uUp;
uniform float uTanX, uTanY;
uniform vec3  uSunDir, uMoonDir, uSunRGB, uMoonRGB, uSkyRGB;
uniform float uSunE, uMoonE, uSkyE, uSunAlt;
uniform float uExposure, uAmbK, uMoonOn, uGlassScatter;
uniform vec3  uMeanTau;
uniform sampler2D uGlass, uSurf, uWallTex, uFloorTex, uVaultTex, uStoneTex, uBronzeTex, uFrontalTex, uLinenTex, uCarpetTex;
uniform int   uShadowSteps, uMarchSteps, uBeamSamples, uAreaN, uShaftSteps;
uniform float uHazeSun, uHazeMoon, uNight, uCandleOn, uTime;

const float HW=${F(W.half_width)}, YS=${F(W.springing)}, RISE=${F(W.rise)};
const float APEX=${F(W.apex)}, ARC_C=${F(W.arc_c)}, ARC_R=${F(W.arc_R)};
const float DEPTH=${F(W.depth)}, WT=${F(W.wall_thickness)};
const float WX0=${F(W.window_rect[0])}, WY0=${F(W.window_rect[1])};
const float WX1=${F(W.window_rect[2])}, WY1=${F(W.window_rect[3])};
const float WIN_W=${F(W.win_w)}, WIN_H=${F(W.win_h)}, WIN_CX=${F(W.win_cx)};
const float SUR_W=${F(W.surround_w)}, SUR_D=${F(W.surround_d)};
const bool  FRAME=${W.frame ? "true" : "false"};
const float FR_REB=${F(W.frame_rebate || 0)};
const float FR_W=${F(W.frame_w || 0)}, FR_D=${F(W.frame_d || 0)}, FR_R=${F(W.frame_round || 0)};
const float ROLL_R=${F(W.roll_r || 0)}, ROLL_S=${F(W.roll_s || 0)}, HOOD_R=${F(W.hood_r || 0)}, HOOD_S=${F(W.hood_s || 0)};
const float K_FRESCO=${F((C.tex_gain||{}).fresco || 1)}, K_FLOOR=${F((C.tex_gain||{}).floor || 1.1026)};
const float K_VAULT=${F((C.tex_gain||{}).vault || 2.3428)}, K_STONE=${F((C.tex_gain||{}).stone || 1)};
const float STONE_M=1.2;
const bool  CANDLES=${W.candles ? "true" : "false"};
const float CAND_X=${F(W.candle_x || 1.8)}, CAND_Z=${F(W.candle_z || 0.55)}, FLAME_Y=${F((W.step_h || 0.32) + 1.215)};
const vec3  CANDLE_RGB=vec3(1.0,0.50,0.17)/(0.2126*1.0+0.7152*0.50+0.0722*0.17);
const vec3  BRONZE_ALB=vec3(0.16,0.11,0.06), WAX_ALB=vec3(0.78,0.74,0.64);
const int   NL=${NL};
const vec4  LIGHT[NL]=vec4[NL](${LPS});
const int   NSH=${NSH};
const int   NFL=${NFL};
const bool  SCONCES=${W.sconces ? "true" : "false"}, ALTAR=${W.altar ? "true" : "false"};
const float SCONCE_Y=${F(W.sconce_y || 2.05)};
const bool  VOTIVES=${W.votives ? "true" : "false"}, CARPET=${W.carpet ? "true" : "false"};
const int   NT=${NT}, NVF=${NVF};
const vec3  TIER[NT]=vec3[NT](${TS});
const vec3  VFLAME[NVF]=vec3[NVF](${VFS});
const float VOTIVE_CD=${F(W.votive_cd || 0.25)}, VOTIVE_X=${F(W.votive_x || 2.3)}, VOTIVE_Z=${F(W.votive_z || 2.35)};
const float CARPET_HW=0.62, CARPET_LEN=4.6;
const float K_CARPET=${F((C.tex_gain||{}).carpet || 1)};
const float AL_W=${F(W.altar_w || 1.5)}, AL_D=${F(W.altar_d || 0.62)}, AL_H=${F(W.altar_h || 0.92)}, AL_Z=${F(W.altar_z || 0.95)};
const float K_BRONZE=${F((C.tex_gain||{}).bronze || 1)}, K_FRONTAL=${F((C.tex_gain||{}).altar_frontal || 1)}, K_LINEN=${F((C.tex_gain||{}).altar_linen || 1)};
const int   NGC=${GCN};
const vec3  GC_P[NGC]=vec3[NGC](${GCP});
const float GC_A[NGC]=float[NGC](${GCA});
const vec3  GC_C[NGC]=vec3[NGC](${GCC});
const float PIL_W=${F(W.pilaster_w)}, PIL_D=${F(W.pilaster_d)};
const float PIL_SP=${F(W.pilaster_spacing)}, PIL_Z0=${F(W.pilaster_first_z)};
const int   N_PIL=${W.n_pilasters};
const float STR_Y=${F(W.string_y)}, STR_H=${F(W.string_h)}, STR_D=${F(W.string_d)};
const float NICHE_D=${F(W.niche_d)}, NICHE_W=${F(W.niche_w)};
const float NICHE_Y0=${F(W.niche_y0)}, NICHE_H=${F(W.niche_h)};
const float STEP_D=${F(W.step_depth)}, STEP_H=${F(W.step_h)};
const vec3  ALB_FLOOR=${V3(W.albedo_floor)}, ALB_WALL=${V3(W.albedo_wall)};
const vec3  ALB_VAULT=${V3(W.albedo_vault)}, ALB_STONE=${V3(W.albedo_stone)};
const float GLOSS=${F(W.floor_gloss)}, GLOSS_R=${F(W.floor_gloss_rough)};
const float GLOSS_A=${F(W.floor_gloss_aniso)}, GLOSS_AL=${F(W.floor_gloss_alpha)};
const float DIFF_FRAC=${F(W.glass_diffuse_frac)}, SCAT_RAD=${F(W.glass_scatter_rad)};
const float SUN_R=${F(W.sun_angular_radius)}, MOON_R=${F(W.moon_angular_radius)};
const float GLASS_SPEC=${F(W.glass_spec)};
const float AREA_TOT=${F(C.area_total)};
const float WAVE=0.055;
const float PI=3.14159265359, GOLD=2.39996323;
const vec3  LUM=vec3(0.2126,0.7152,0.0722);

// ---------------- 2-D primitives ---------------- //
float sdSeg(vec2 p, vec2 a, vec2 b){
  vec2 v=b-a, w=p-a; float t=clamp(dot(w,v)/dot(v,v),0.0,1.0);
  return length(w-v*t);
}
float sdArc(vec2 p, vec2 c, float r, float a0, float a1){
  vec2 d=p-c; float ang=atan(d.y,d.x);
  float span=mod(a1-a0, 6.28318530718);
  float del =mod(ang-a0, 6.28318530718);
  if(del<=span) return abs(length(d)-r);
  return min(length(p-(c+r*vec2(cos(a0),sin(a0)))),
             length(p-(c+r*vec2(cos(a1),sin(a1)))));
}
// window opening, in its own plane. Boundary distance + inside test: a min/max
// CSG of rectangle and arch collapses to zero along the springing line and
// stops the sphere tracer dead there.
float lancet2d(float x, float y){
  // KAIST window: a round arch (semicircle of radius a on the jambs)
  float a=WIN_W*0.5; vec2 p=vec2(x,y);
  float sp=WY0+WIN_H-a;
  float d=sdSeg(p, vec2(WIN_CX-a,WY0), vec2(WIN_CX+a,WY0));
  d=min(d, sdSeg(p, vec2(WIN_CX-a,WY0), vec2(WIN_CX-a,sp)));
  d=min(d, sdSeg(p, vec2(WIN_CX+a,WY0), vec2(WIN_CX+a,sp)));
  d=min(d, sdArc(p, vec2(WIN_CX,sp), a, 0.0, PI));
  bool ins = abs(x-WIN_CX)<=a && y>=WY0 && (y<=sp || length(p-vec2(WIN_CX,sp))<=a);
  return ins ? -d : d;
}
float lancet2d_original(float x, float y){
  float a=WIN_W*0.5;
  float sp=WY0+WIN_H*(1.0-0.86602540378/1.5);
  float R=2.0*a; vec2 p=vec2(x,y);
  float d=sdSeg(p, vec2(WIN_CX-a,WY0), vec2(WIN_CX+a,WY0));
  d=min(d, sdSeg(p, vec2(WIN_CX-a,WY0), vec2(WIN_CX-a,sp)));
  d=min(d, sdSeg(p, vec2(WIN_CX+a,WY0), vec2(WIN_CX+a,sp)));
  d=min(d, sdArc(p, vec2(WIN_CX-a,sp), R, 0.0, PI/3.0));
  d=min(d, sdArc(p, vec2(WIN_CX+a,sp), R, atan(0.86602540378,-0.5), PI));
  float rL=length(p-vec2(WIN_CX-a,sp)), rR=length(p-vec2(WIN_CX+a,sp));
  bool ins = abs(x-WIN_CX)<=a && y>=WY0 && (y<=sp || (rL<=R && rR<=R));
  return ins ? -d : d;
}
float vault2d(float x, float y){
  float aR=atan(APEX-YS, ARC_C); vec2 p=vec2(x,y);
  float d=sdSeg(p, vec2(-HW,0.0), vec2(HW,0.0));
  d=min(d, sdSeg(p, vec2(-HW,0.0), vec2(-HW,YS)));
  d=min(d, sdSeg(p, vec2( HW,0.0), vec2( HW,YS)));
  d=min(d, sdArc(p, vec2(-ARC_C,YS), ARC_R, 0.0, aR));
  d=min(d, sdArc(p, vec2( ARC_C,YS), ARC_R, PI-aR, PI));
  float rR=length(p-vec2(-ARC_C,YS)), rL=length(p-vec2(ARC_C,YS));
  bool ins = abs(x)<=HW && y>=0.0 && (y<=YS || (rR<=ARC_R && rL<=ARC_R));
  return ins ? -d : d;
}
float sdRBox2(vec2 p, vec2 b, float r){
  vec2 q=abs(p)-b+r;
  return length(max(q,0.0))+min(max(q.x,q.y),0.0)-r;
}
// the carved window frame (solid > 0 outside): a profile swept round the opening - a rounded band standing
// FR_D proud, a roll moulding on its inner edge, a hood moulding over the arch (mirrors sdf2.frame_sdf)
float frameSDF(vec3 p){
  float s=lancet2d(p.x,p.y)+FR_REB, t=p.z;
  float band=sdRBox2(vec2(s-FR_W*0.5, t-(FR_D-0.05)*0.5), vec2(FR_W*0.5, (FR_D+0.05)*0.5), FR_R);
  float roll=length(vec2(s-ROLL_S, t-FR_D))-ROLL_R;
  float sp=WY0+WIN_H-WIN_W*0.5;
  float hood=max(length(vec2(s-HOOD_S, t))-HOOD_R, (sp-0.05)-p.y);
  return min(min(band, roll), hood);
}
// two candlesticks on the step (mirrors sdf2.candle_parts): x = stick, y = wax
float sdCCyl(vec3 p, vec2 c, float r, float y0, float y1){
  float dr=length(p.xz-c)-r, dy=max(y0-p.y, p.y-y1);
  return length(max(vec2(dr,dy),0.0))+min(max(dr,dy),0.0);
}
vec2 candleParts(vec3 p){
  float y0=STEP_H, st=1e9, wx=1e9;
  for(int i=0;i<2;i++){
    vec2 c=vec2(i==0 ? -CAND_X : CAND_X, CAND_Z);
    float d=sdCCyl(p,c,0.11,y0,y0+0.045)-0.006;
    d=min(d, sdCCyl(p,c,0.020,y0,y0+0.90));
    d=min(d, length(p-vec3(c.x,y0+0.46,c.y))-0.045);
    d=min(d, length(p-vec3(c.x,y0+0.16,c.y))-0.032);
    d=min(d, sdCCyl(p,c,0.075,y0+0.885,y0+0.905)-0.004);
    st=min(st,d);
    wx=min(wx, sdCCyl(p,c,0.032,y0+0.905,y0+1.18)-0.003);
  }
  return vec2(st,wx);
}
float sdBox3(vec3 p, vec3 c, vec3 h){
  vec3 d=abs(p-c)-h;
  return length(max(d,0.0))+min(max(d.x,max(d.y,d.z)),0.0);
}

// church furnishings (mirrors sdf2.detail_parts): x = metal, y = wax, z = altar, w = votive glass cups
vec4 detailParts(vec3 p){
  float metal=1e9, wax=1e9, alt=1e9, cup=1e9;
  if(SCONCES){
    for(int i=0;i<N_PIL;i++){
      float zc=PIL_Z0+float(i)*PIL_SP;
      for(int s=0;s<2;s++){
        float sx=s==0 ? -1.0 : 1.0, fx=sx*(HW-PIL_D);
        metal=min(metal, sdBox3(p, vec3(fx-sx*0.006, SCONCE_Y-0.06, zc), vec3(0.008,0.09,0.05)));
        metal=min(metal, sdBox3(p, vec3(fx-sx*0.15, SCONCE_Y-0.03, zc), vec3(0.15,0.008,0.008)));
        vec2 c=vec2(fx-sx*0.30, zc);
        metal=min(metal, sdCCyl(p,c,0.055,SCONCE_Y-0.01,SCONCE_Y+0.005)-0.003);
        wax=min(wax, sdCCyl(p,c,0.022,SCONCE_Y+0.005,SCONCE_Y+0.20)-0.002);
      }
    }
  }
  if(ALTAR){
    float body=sdBox3(p, vec3(0.0, STEP_H+(AL_H-0.06)*0.5, AL_Z), vec3(AL_W*0.5,(AL_H-0.06)*0.5,AL_D*0.5));
    float mensa=sdBox3(p, vec3(0.0, STEP_H+AL_H-0.03, AL_Z), vec3(AL_W*0.5+0.04,0.03,AL_D*0.5+0.04));
    alt=min(body,mensa)-0.004;
  }
  if(VOTIVES){
    for(int s=0;s<2;s++){
      float x0=s==0 ? -VOTIVE_X : VOTIVE_X;
      metal=min(metal, sdBox3(p, vec3(x0-0.35, 0.55, VOTIVE_Z), vec3(0.012,0.55,0.20)));
      metal=min(metal, sdBox3(p, vec3(x0+0.35, 0.55, VOTIVE_Z), vec3(0.012,0.55,0.20)));
    }
    for(int i=0;i<NT;i++){
      vec3 t=TIER[i];
      metal=min(metal, sdBox3(p, vec3(t.x, t.y-0.015, t.z), vec3(0.35,0.015,0.07)));
      for(int j=0;j<5;j++){
        float dx=-0.26+0.13*float(j);
        cup=min(cup, sdCCyl(p, vec2(t.x+dx, t.z), 0.028, t.y, t.y+0.06)-0.002);
      }
    }
  }
  return vec4(metal,wax,alt,cup);
}

// ---------------- the chapel: negative inside the air ---------------- //
float airSDF(vec3 p){
  float d = max(vault2d(p.x,p.y), max(-p.z, p.z-DEPTH));
  // the aperture slab overlaps the nave; merely touching at z=0 would seal it
  d = min(d, max(lancet2d(p.x,p.y), max(-(p.z+WT), p.z-0.6)));
  if(!FRAME) d = min(d, max(lancet2d(p.x,p.y)-SUR_W, max(-(p.z+0.02), p.z-SUR_D)));
  for(int i=0;i<=N_PIL;i++){
    float zc = PIL_Z0 + (float(i)-0.5)*PIL_SP;
    if(zc<0.6 || zc>DEPTH-0.6) continue;
    for(int s=0;s<2;s++){
      float sx = s==0 ? -1.0 : 1.0;
      d = min(d, sdBox3(p, vec3(sx*(HW+NICHE_D*0.5), NICHE_Y0+NICHE_H*0.5, zc),
                           vec3(NICHE_D*0.5+0.02, NICHE_H*0.5, NICHE_W*0.5)));
    }
  }
  float solid = 1e9;
  for(int i=0;i<N_PIL;i++){
    float zc = PIL_Z0 + float(i)*PIL_SP;
    for(int s=0;s<2;s++){
      float sx = s==0 ? -1.0 : 1.0;
      solid = min(solid, sdBox3(p, vec3(sx*(HW-PIL_D*0.5), YS*0.5, zc),
                                   vec3(PIL_D*0.5+0.02, YS*0.5, PIL_W*0.5)));
    }
  }
  for(int s=0;s<2;s++){
    float sx = s==0 ? -1.0 : 1.0;
    solid = min(solid, sdBox3(p, vec3(sx*(HW-STR_D*0.5), STR_Y, DEPTH*0.5),
                                 vec3(STR_D*0.5+0.02, STR_H*0.5, DEPTH*0.5)));
  }
  solid = min(solid, sdBox3(p, vec3(0.0, STEP_H*0.5, STEP_D*0.5),
                               vec3(HW, STEP_H*0.5, STEP_D*0.5)));
  if(FRAME) solid = min(solid, frameSDF(p));
  if(CANDLES){ vec2 cw=candleParts(p); solid=min(solid, min(cw.x,cw.y)); }
  if(SCONCES || ALTAR || VOTIVES){ vec4 dp=detailParts(p); solid=min(solid, min(min(dp.x, dp.y), min(dp.z, dp.w))); }
  return max(d, -solid);
}
vec3 calcNormal(vec3 p){
  const float e=2.5e-3;
  vec2 k=vec2(1,-1);
  vec3 n = k.xyy*airSDF(p+k.xyy*e)+k.yyx*airSDF(p+k.yyx*e)
         + k.yxy*airSDF(p+k.yxy*e)+k.xxx*airSDF(p+k.xxx*e);
  return -normalize(n);
}
float march(vec3 ro, vec3 rd){
  float t=1e-3;
  for(int i=0;i<160;i++){
    if(i>=uMarchSteps) break;
    float d=-airSDF(ro+t*rd);
    if(d<1.2e-3) break;
    t += max(d,6e-4)*0.92;
    if(t>40.0) break;
  }
  return t;
}
float softShadow(vec3 ro, vec3 rd, float tmax){
  float res=1.0, t=0.06;
  if(tmax<=0.07) return 1.0;
  for(int i=0;i<64;i++){
    if(i>=uShadowSteps || t>=tmax) break;
    float h=-airSDF(ro+t*rd);
    res=min(res, clamp(14.0*h/max(t,1e-4),0.0,1.0));
    if(h<1.5e-3) break;
    t += clamp(h,0.02,0.6);
  }
  return clamp(res,0.0,1.0);
}
float calcAO(vec3 p, vec3 n){
  float occ=0.0, w=1.0, radius=0.55;
  for(int i=1;i<=5;i++){
    float h=radius*float(i)/5.0;
    float d=-airSDF(p+n*h);
    occ += (h-min(d,h))*w; w*=0.72;
  }
  return clamp(1.0-1.15*occ/radius, 0.30, 1.0);
}
int materialId(vec3 p, vec3 n){
  int mid=1;
  if(p.y > YS+0.02) mid=2;
  bool isFlat = n.y>0.88;
  if(isFlat && p.y < STEP_H+0.02) mid=0;
  bool nearStr = abs(p.y-STR_Y) < STR_H*0.5+0.03;
  bool nearPil = false;
  for(int i=0;i<N_PIL;i++){
    float zc=PIL_Z0+float(i)*PIL_SP;
    if(abs(p.z-zc) < PIL_W*0.5+0.03) nearPil=true;
  }
  bool side = abs(p.x) > HW-PIL_D-0.05;
  if(side && (nearStr || (nearPil && p.y<YS))) mid=3;
  if(abs(p.z-STEP_D)<0.05 && p.y<STEP_H+0.02) mid=3;
  float l=lancet2d(p.x,p.y);
  if(FRAME){ if(frameSDF(p)<0.006 && p.z>-0.01) mid=3; }
  else if(p.z<SUR_D+0.02 && l<SUR_W+0.03 && l>-0.02) mid=3;
  if(p.z<-0.01) mid=4;
  if(CANDLES){ vec2 cw=candleParts(p); if(cw.x<0.008) mid=5; if(cw.y<0.008 && cw.y<=cw.x) mid=6; }
  if(SCONCES || ALTAR || VOTIVES){ vec4 dp=detailParts(p); if(dp.x<0.008) mid=5; if(dp.y<0.008) mid=6;
                                  if(dp.z<0.008) mid=7; if(dp.w<0.008) mid=8; }
  return mid;
}
vec3 texLin(sampler2D t, vec2 uv){
  vec3 c = texture(t, uv).rgb;
  return mix(c/12.92, pow((c+0.055)/1.055, vec3(2.4)), step(vec3(0.04045), c));
}
// SDXL-painted chapel (KAIST version), mirrors render2._apply_chapel_textures:
// a fresco strip round all four walls, the starry vault (also on the lunettes), flagstones, and dressed stone
// with drawn joints (voussoirs round the arch, courses up the jambs) for the frame, pilasters, string and step
float mirror1(float t){ t = mod(t, 2.0); return t <= 1.0 ? t : 2.0 - t; }
float hash1(float k){ return fract(sin(k*12.9898+4.1)*43758.5453); }
float jointF(float q, float w){ float f=abs(q-floor(q+0.5)); return 1.0-clamp((f-w)/(w*0.8),0.0,1.0); }
// position along the window opening's outline (m): up the left jamb, round the arch, down the right jamb
float contourC(vec3 p){
  float a=WIN_W*0.5, sp=WY0+WIN_H-a, hj=sp-WY0;
  if(p.y>sp){ float th=atan(p.y-sp, p.x-WIN_CX); return hj + a*(PI-th); }
  if(p.x<WIN_CX) return p.y-WY0;
  return hj + a*PI + (sp-p.y);
}
vec3 stoneAt(vec3 p, int kind){
  float a=WIN_W*0.5, sp=WY0+WIN_H-a, hj=sp-WY0, jw=0.0065;
  float blk, jt; vec2 uv;
  if(kind==0){
    float lw=lancet2d(p.x,p.y), th=atan(p.y-sp, p.x-WIN_CX);
    float qa=(PI-th)/(PI/9.0), ra=(a+max(lw,0.0))*PI/9.0;
    float qj=(p.y-WY0)/(hj/8.0) + (p.x<WIN_CX ? 0.0 : 50.0);
    if(p.y>sp){ blk=floor(qa)+100.0; jt=jointF(qa, jw/ra); }
    else { blk=floor(qj); jt=jointF(qj, jw/(hj/8.0)); }
    if(p.y<WY0-0.01){ blk=200.0; jt=0.0; }
    uv=vec2(contourC(p), lw+p.z)/STONE_M;
  } else if(kind==1){
    float q=p.y/(YS/6.0); blk=floor(q)+7.0*floor(p.z+0.5); jt=jointF(q, jw/(YS/6.0));
    uv=vec2(p.z+abs(p.x), p.y)/STONE_M;
  } else if(kind==2){
    float q=p.z/0.8; blk=floor(q)+300.0+(p.x>0.0?50.0:0.0); jt=jointF(q, jw/0.8);
    uv=vec2(p.z+abs(p.x), p.y+abs(p.x))/STONE_M;
  } else if(kind==3){
    float q=p.x/0.8; blk=floor(q)+400.0; jt=jointF(q, jw/0.8);
    uv=vec2(p.x, p.y)/STONE_M;
  } else {
    blk=500.0; jt=0.0; uv=vec2(contourC(p), -p.z)/STONE_M;
  }
  uv=vec2(mirror1(uv.x+0.37*float(kind)), mirror1(uv.y));
  float tint=0.93+0.14*hash1(blk);
  return texLin(uStoneTex, clamp(uv,0.0,1.0))*K_STONE*tint*(1.0-0.55*jt);
}
vec3 albedoAt(vec3 p, int mid, vec3 n){
  // SDXL-painted furnishings: bronze for all metal, the altar's crimson frontal, linen top and stone sides
  if(mid==5) return texLin(uBronzeTex, vec2(mirror1((p.x+p.z)*1.6), mirror1(p.y*1.6+p.x*0.3)))*K_BRONZE;
  if(mid==6) return WAX_ALB;
  if(mid==8) return vec3(0.45,0.25,0.08);                     // amber votive glass
  if(mid==0 && CARPET && abs(p.x)<CARPET_HW && p.z>STEP_D+0.05 && p.z<DEPTH-0.4)
    return texLin(uCarpetTex, vec2(clamp((p.x+CARPET_HW)/(2.0*CARPET_HW),0.0,1.0), mirror1((p.z-STEP_D-0.05)/CARPET_LEN)))*K_CARPET;
  if(mid==7){
    float yb=STEP_H, yt=STEP_H+AL_H-0.06;
    if(n.z>0.6 && p.y<yt+0.002)
      return texLin(uFrontalTex, vec2(clamp((p.x+AL_W*0.5)/AL_W,0.0,1.0), clamp((yt-p.y)/(yt-yb),0.0,1.0)))*K_FRONTAL;
    if(n.y>0.6)
      return texLin(uLinenTex, vec2(clamp((p.x+AL_W*0.5+0.04)/(AL_W+0.08),0.0,1.0),
                                    clamp((p.z-(AL_Z-AL_D*0.5-0.04))/(AL_D+0.08),0.0,1.0)))*K_LINEN;
    return texLin(uStoneTex, vec2(mirror1((p.x+p.z)/STONE_M), mirror1(p.y/STONE_M)))*K_STONE;
  }
  vec3 a = mid==0 ? ALB_FLOOR : (mid==1 ? ALB_WALL : (mid==2 ? ALB_VAULT : ALB_STONE));
  bool endw = p.z < 0.15 || p.z > DEPTH-0.15;
  if(mid==0){
    a = texLin(uFloorTex, vec2(clamp((p.x+HW)/(2.0*HW),0.0,1.0), clamp(p.z/DEPTH,0.0,1.0))) * K_FLOOR;
  } else if(mid==1){
    // one fresco strip all round the room: left wall, back wall, right wall, window wall
    float per=2.0*DEPTH+4.0*HW, s;
    if(p.z<0.15) s=2.0*DEPTH+2.0*HW+(HW-p.x);
    else if(p.z>DEPTH-0.15) s=DEPTH+(p.x+HW);
    else if(p.x<0.0) s=p.z+max(-p.x-HW,0.0);
    else s=DEPTH+2.0*HW+(DEPTH-p.z)+max(p.x-HW,0.0);
    a = texLin(uWallTex, vec2(clamp(s/per,0.0,1.0), clamp(1.0-p.y/YS,0.0,1.0))) * K_FRESCO;
  } else if(mid==2 && endw){
    // the lunettes: the starry sky carries on down to the springing
    bool back = p.z > DEPTH*0.5;
    vec2 uv = back ? vec2((p.x+HW)/DEPTH, 0.55+(APEX-p.y)/9.8) : vec2(0.42+(p.x+HW)/DEPTH, 0.02+(APEX-p.y)/9.8);
    a = clamp(texLin(uVaultTex, clamp(uv,0.0,1.0)) * K_VAULT, 0.0, 0.95);
  } else if(mid==2){
    // along the vault's own curve (arc length from the springing to the apex), not across the nave's width:
    // near the springing the vault is almost vertical and an x mapping smears the painting into streaks
    float aR = atan(APEX-YS, ARC_C);
    float s = clamp(atan(p.y-YS, abs(p.x)+ARC_C)/aR, 0.0, 1.0);
    float tv = p.x >= 0.0 ? 1.0-0.5*s : 0.5*s;
    a = clamp(texLin(uVaultTex, vec2(clamp(p.z/DEPTH,0.0,1.0), tv)) * K_VAULT, 0.0, 0.95);
  } else {
    int kind;
    bool onFrame = FRAME ? (frameSDF(p)<0.006 && p.z>-0.01) : (p.z<SUR_D+0.02 && lancet2d(p.x,p.y)<SUR_W+0.03);
    bool str = abs(p.y-STR_Y) < STR_H*0.5+0.03;
    bool stp = abs(p.z-STEP_D)<0.05 && p.y<STEP_H+0.02;
    if(mid==4) kind=4; else if(onFrame) kind=0; else if(stp) kind=3; else if(str) kind=2; else kind=1;
    a = stoneAt(p, kind);
  }
  return a;
}

// ---------------- glass ---------------- //
vec3 srgbToLin(vec3 c){
  return mix(c/12.92, pow((c+0.055)/1.055, vec3(2.4)), step(vec3(0.04045), c));
}
vec2 winUV(vec3 p){ return vec2((p.x-WX0)/(WX1-WX0), (p.y-WY0)/(WY1-WY0)); }
// light-transport lookups (beams, shafts, reflections) read the full-resolution level explicitly: they run in
// loops and branches where screen-space derivatives are undefined
vec4 glassAt(vec2 uv){
  if(uv.x<0.0||uv.x>1.0||uv.y<0.0||uv.y>1.0) return vec4(0.0);
  vec4 t=textureLod(uGlass, vec2(uv.x,1.0-uv.y), 0.0);
  return vec4(srgbToLin(t.rgb)*t.a, t.a);
}
vec4 surfAt(vec2 uv){
  if(uv.x<0.0||uv.x>1.0||uv.y<0.0||uv.y>1.0) return vec4(0.5,0.5,0.0,0.0);
  return textureLod(uSurf, vec2(uv.x,1.0-uv.y), 0.0);
}
// what the camera sees of the window: mip-mapped (one level sharper, as render2), sampled in uniform control
// flow so the derivatives are defined; a = the glass's coverage of the pixel (0 lead .. 1 glass)
vec4 glassView(vec2 uv){
  vec4 t=texture(uGlass, vec2(uv.x,1.0-uv.y), -1.0);
  bool inside = uv.x>=0.0 && uv.x<=1.0 && uv.y>=0.0 && uv.y<=1.0;
  return inside ? vec4(srgbToLin(t.rgb)*t.a, t.a) : vec4(0.0);
}
vec4 surfView(vec2 uv){
  vec4 t=texture(uSurf, vec2(uv.x,1.0-uv.y), -1.0);
  bool inside = uv.x>=0.0 && uv.x<=1.0 && uv.y>=0.0 && uv.y<=1.0;
  return inside ? t : vec4(0.5,0.5,0.0,0.0);
}
const vec3 LEAD_ALB=vec3(0.085,0.085,0.080);
// the shafts read a blurred level of the glass (pieces of ~1.5 cm): each pixel's ray crosses many lead lines,
// and the full-detail texture made neighbouring pixels sparkle
vec3 glassShaft(vec2 uv){
  if(uv.x<0.0||uv.x>1.0||uv.y<0.0||uv.y>1.0) return vec3(0.0);
  vec4 t=textureLod(uGlass, vec2(uv.x,1.0-uv.y), 3.5);
  return srgbToLin(t.rgb)*t.a;
}

// ---------------- the sky, with the sun and moon in it ---------------- //
vec3 skyRadiance(vec3 d){
  vec3 skyc = uSkyRGB/max(dot(uSkyRGB,LUM),1e-6);
  float grad = 0.8+0.6*(1.0-clamp(d.y,0.0,1.0));
  vec3 L = (uSkyE/PI)*grad*skyc;
  if(d.y<0.0){
    float gE = uSkyE + uSunE*max(sin(radians(uSunAlt)),0.0);
    L = (0.22*gE/PI)*vec3(1.0,0.95,0.86);
  }
  float mE = uMoonE*uMoonOn;
  for(int b=0;b<2;b++){
    float E = b==0 ? uSunE : mE;
    if(E<=0.0) continue;
    vec3 sd = b==0 ? uSunDir : uMoonDir;
    vec3 rgb = b==0 ? uSunRGB : uMoonRGB;
    rgb /= max(dot(rgb,LUM),1e-6);
    float ar = b==0 ? SUN_R : MOON_R;
    float ang = acos(clamp(dot(d,sd),-1.0,1.0));
    float disc = 1.0-clamp((ang-ar*0.75)/(ar*0.5),0.0,1.0);
    L += disc*(E/(PI*ar*ar))*rgb;
    // Analytic glare. The offline renderer runs a real Gaussian bloom pass;
    // the shader cannot afford a second pass, so the corona is modelled
    // directly as E*k/(ang^2+s^2), tuned to match the offline halo.
    L += rgb*E*7.0e-5/(ang*ang + 1.0e-4);
  }
  return L;
}

// ---------------- light transport ---------------- //
vec3 beamT(vec3 P, vec3 L, float cone){
  vec3 acc=vec3(0.0);
  vec3 up = abs(L.y)>0.9 ? vec3(1,0,0) : vec3(0,1,0);
  vec3 t1=normalize(cross(L,up)), t2=cross(L,t1);
  for(int k=0;k<32;k++){
    if(k>=uBeamSamples) break;
    float r=sqrt((float(k)+0.5)/float(uBeamSamples))*cone, a=GOLD*float(k);
    vec3 d=normalize(L+t1*(r*cos(a))+t2*(r*sin(a)));
    float sIn = -P.z/d.z;
    if(sIn<=0.0) continue;
    vec4 gi=glassAt(winUV(P+sIn*d));
    float ao=glassAt(winUV(P+((-WT-P.z)/d.z)*d)).a;
    acc += gi.rgb*ao;
  }
  return acc/float(uBeamSamples);
}
vec3 areaLight(vec3 P, vec3 N, vec3 ext){
  if(max(ext.r,max(ext.g,ext.b))<=0.0) return vec3(0.0);
  float dA=(WX1-WX0)*(WY1-WY0)/float(uAreaN*uAreaN);
  vec3 acc=vec3(0.0);
  for(int j=0;j<12;j++){ if(j>=uAreaN) break;
    for(int i=0;i<12;i++){ if(i>=uAreaN) break;
      vec2 uv=(vec2(float(i),float(j))+0.5)/float(uAreaN);
      vec3 Q=vec3(WX0+uv.x*(WX1-WX0), WY0+uv.y*(WY1-WY0), 0.0);
      vec3 w=Q-P; float r2=max(dot(w,w),1e-6); vec3 wd=w*inversesqrt(r2);
      float ci=max(dot(wd,N),0.0), cj=max(-wd.z,0.0);
      if(ci<=0.0||cj<=0.0) continue;
      acc += glassAt(uv).rgb*(ci*cj/r2)*dA/PI;
    }
  }
  return acc*ext;
}

// hue-preserving filmic curve (see src/v2/render2.py)
vec3 aces(vec3 x){
  const float a=2.51,b=0.03,c=2.43,d=0.59,e=0.14;
  return clamp((x*(a*x+b))/(x*(c*x+d)+e),0.0,1.0);
}
// night vision (Purkinje shift, mirrors render2.scotopic): in the dark the eye uses its rods - most sensitive
// to blue-green and colour-blind - so moonlight reads blue-white; bright pixels (the window) keep their colour
vec3 scotopic(vec3 x){
  if(uNight<=0.0) return x;
  float X=dot(x,vec3(0.4124,0.3576,0.1805)), Y=dot(x,vec3(0.2126,0.7152,0.0722)), Z=dot(x,vec3(0.0193,0.1192,0.9505));
  float Ys=max(0.36169*Z+1.18214*Y-0.36633*X,0.0);
  float q=clamp((Y-0.03)/(0.30-0.03),0.0,1.0);
  float w=uNight*(1.0-q)*(1.0-q);
  vec3 tint=vec3(0.50,0.72,1.35)/(0.2126*0.50+0.7152*0.72+0.0722*1.35);   // moonlit blue
  return mix(x, Ys*tint, w);
}
vec3 tonemap(vec3 lin){
  vec3 x=scotopic(max(lin*uExposure,0.0));
  float L=max(dot(x,LUM),1e-8);
  float Lt=aces(vec3(L)).x;
  vec3 c=x/L;
  float w=pow(clamp((Lt-0.80)/0.20,0.0,1.0),2.0);
  vec3 y=clamp(Lt*mix(c,vec3(1.0),w),0.0,1.0);
  return mix(y*12.92, 1.055*pow(y,vec3(1.0/2.4))-0.055, step(vec3(0.0031308),y));
}

// ---------------- light shafts (mirrors render2.light_shafts) ---------------- //
// single scattering of the sun / moon beam in the chapel's dusty air, marched along the camera ray: at each
// step the light is what crossed the glass at z = 0 and cleared the outer face of the reveal, so every pane
// draws its own coloured shaft. Henyey-Greenstein phase, g = 0.45 (dust scatters forward).
const float HG=0.45;
const float BEAM_SPREAD=0.02;
// uneven air (mirrors render2.smoke_density): two octaves of value noise, drifting slowly up through the day
float hash3(vec3 p){ return fract(sin(dot(p, vec3(127.1,311.7,74.7)))*43758.5453); }
float vnoise(vec3 p){
  vec3 i=floor(p), f=p-i, w=f*f*(3.0-2.0*f);
  float n=0.0;
  for(int c=0;c<8;c++){
    vec3 o=vec3(float(c&1), float((c>>1)&1), float((c>>2)&1));
    vec3 ww=mix(1.0-w, w, o);
    n+=hash3(i+o)*ww.x*ww.y*ww.z;
  }
  return n;
}
float smokeDensity(vec3 X){
  vec3 q=X/0.9+vec3(0.13,-0.35,0.07)*uTime;
  float n=0.62*vnoise(q)+0.38*vnoise(q*2.03+17.0);
  return exp(3.0*(n-0.5))/1.065;                    // mean 1 over the room
}
vec3 shafts(vec3 D, float tmax, vec2 frag, vec3 ext){
  vec3 res=vec3(0.0);
  // white-noise jitter (an ordered pattern would print a fine mesh over the shafts); more steps keep it quiet
  float jit=fract(sin(dot(frag, vec2(12.9898,78.233)))*43758.5453);
  float mE=uMoonE*uMoonOn;
  for(int b=0;b<2;b++){
    float Ei = b==0 ? uSunE : mE;
    vec3 Ld  = b==0 ? uSunDir : uMoonDir;
    vec3 rgb = b==0 ? uSunRGB : uMoonRGB;
    float hz = b==0 ? uHazeSun : uHazeMoon;
    if(Ei<=0.0 || Ld.z>=-1e-4) continue;
    float c=dot(D,Ld);
    float ph=(1.0-HG*HG)/(4.0*PI*pow(max(1.0+HG*HG-2.0*HG*c,1e-6),1.5));
    vec3 acc=vec3(0.0);
    float dt=tmax/float(uShaftSteps);
    vec3 up=abs(Ld.y)<0.9 ? vec3(0,1,0) : vec3(1,0,0);
    vec3 t1=normalize(cross(Ld,up)), t2=cross(Ld,t1);
    for(int k=0;k<96;k++){
      if(k>=uShaftSteps) break;
      vec3 X=uEye+(float(k)+jit)*dt*D;
      // each step looks back along a slightly different direction inside the beam's spread: the same, evenly
      // spread set for every pixel (per-pixel random directions sparkled as grain)
      float u1=fract(float(k)*0.618034+0.31), u2=fract(float(k)*0.754877+0.17);
      float rr=BEAM_SPREAD*sqrt(u1);
      vec3 dk=normalize(Ld+t1*(rr*cos(6.2831853*u2))+t2*(rr*sin(6.2831853*u2)));
      float si=-X.z/dk.z;
      if(si<=0.0) continue;
      vec3 gi=glassShaft(winUV(X+si*dk));
      float ap=surfAt(winUV(X+((-WT-X.z)/dk.z)*dk)).a;
      acc+=gi*step(0.5,ap)*smokeDensity(X);
    }
    res+=acc*dt*(Ei*(1.0-DIFF_FRAC))*rgb*(hz*ph);
  }
  float dt=tmax/float(uShaftSteps);
  // candle halo: each flame lights the smoke around it
  if(uCandleOn>0.0){
    vec3 h=vec3(0.0);
    for(int k=0;k<96;k++){
      if(k>=uShaftSteps) break;
      vec3 X=uEye+(float(k)+jit)*dt*D;
      float md=smokeDensity(X);
      for(int i=0;i<NL;i++){
        vec3 v=LIGHT[i].xyz-X;
        float r2=max(dot(v,v),4e-4);
        float c=dot(D,v)*inversesqrt(r2);
        h+=(1.0-HG*HG)/(4.0*PI*pow(max(1.0+HG*HG-2.0*HG*c,1e-6),1.5))/r2*md*LIGHT[i].w*1e-5;
      }
    }
    res+=h*dt*uHazeSun*uCandleOn*CANDLE_RGB;
  }
  // the glass's diffused light leaves the window in every direction: its glow in the air (4 x 8 patches)
  if(max(ext.r,max(ext.g,ext.b))>0.0 && GC_A[0]>=0.0){
    vec3 gacc=vec3(0.0);
    int n2=max(8, uShaftSteps/4);
    float dt2=tmax/float(n2);
    for(int k=0;k<32;k++){
      if(k>=n2) break;
      vec3 X=uEye+(float(k)+jit)*dt2*D;
      float md=smokeDensity(X);
      for(int j=0;j<NGC;j++){
        vec3 v=GC_P[j]-X; float r2=dot(v,v), r=max(sqrt(r2),1e-3);
        float om=GC_A[j]*max(-v.z/r,0.0)/max(r2,GC_A[j]);
        float c=dot(D,v)/r;
        float ph=(1.0-HG*HG)/(4.0*PI*pow(max(1.0+HG*HG-2.0*HG*c,1e-6),1.5));
        gacc+=om*ph*GC_C[j]*md;
      }
    }
    res+=gacc*ext/PI*uHazeSun*dt2;
  }
  return res;
}

void main(){
  vec2 uv=(gl_FragCoord.xy/uRes)*2.0-1.0;
  vec3 D=normalize(uFwd+uRight*(uv.x*uTanX)+uUp*(uv.y*uTanY));
  float mE=uMoonE*uMoonOn;

  float tArch=march(uEye,D);
  float tGlass = D.z<-1e-6 ? -uEye.z/D.z : 1e9;
  vec3 Qg=uEye+tGlass*D;
  vec4 gh=glassView(winUV(Qg));
  vec4 sh=surfView(winUV(Qg));
  bool inAp = sh.a>0.5 && tGlass>0.0;
  bool seesGlass = inAp && gh.a>0.35 && tGlass<tArch;
  bool seesLead  = inAp && gh.a<=0.35 && tGlass<tArch;

  float t = (seesGlass||seesLead) ? tGlass : tArch;
  vec3 P = uEye+t*D;
  vec3 N = (seesGlass||seesLead) ? vec3(0,0,1) : calcNormal(P);
  int mid = (seesGlass||seesLead) ? 3 : materialId(P,N);
  float ao = (seesGlass||seesLead) ? 1.0 : calcAO(P,N);

  // exterior illuminance on the glass
  vec3 ext = uSkyE*0.5*uSkyRGB;
  if(uSunE>0.0 && uSunDir.z<0.0) ext += uSunE*(-uSunDir.z)*DIFF_FRAC*uSunRGB;
  if(mE>0.0   && uMoonDir.z<0.0) ext += mE*(-uMoonDir.z)*DIFF_FRAC*uMoonRGB;
  vec3 extMean = (uSkyE/PI)*uSkyRGB;
  if(uSunE>0.0 && uSunDir.z<0.0) extMean += uSunE*(-uSunDir.z)/PI*uSunRGB;
  if(mE>0.0   && uMoonDir.z<0.0) extMean += mE*(-uMoonDir.z)/PI*uMoonRGB;

  // each window pixel is part glass (gh.a) and part lead: shade both and blend, so came edges are smooth
  bool cover = inAp && tGlass<tArch;
  vec3 glassL = vec3(0.0);
  vec3 radiance;
  if(cover){
    vec3 Qo = uEye + ((-WT-uEye.z)/D.z)*D;
    bool exits = surfAt(winUV(Qo)).a>0.5;
    float scat = sh.b*uGlassScatter;
    vec3 Lth = exits ? mix(skyRadiance(D), extMean, scat) : extMean*0.16;
    vec3 gn = normalize(vec3((sh.r-0.5)*2.0*WAVE, (sh.g-0.5)*2.0*WAVE, 1.0));
    float cosv = clamp(-dot(D,gn),0.0,1.0);
    float Fr = 0.0426+0.9574*pow(1.0-cosv,5.0);
    vec3 roomL = extMean*0.05;
    glassL = gh.rgb*Lth*(1.0-Fr) + Fr*gh.a*roomL*GLASS_SPEC;
  }
  {
    vec3 E=vec3(0.0);
    for(int b=0;b<2;b++){
      float Ei = b==0 ? uSunE : mE;
      vec3 Ld  = b==0 ? uSunDir : uMoonDir;
      vec3 rgb = b==0 ? uSunRGB : uMoonRGB;
      float ar = b==0 ? SUN_R : MOON_R;
      if(Ei<=0.0 || Ld.z>=0.0) continue;
      float cn=max(dot(N,Ld),0.0);
      if(cn<=0.0) continue;
      float tw = max(-P.z/Ld.z,0.0)-0.02;   // stop at the window plane
      float s = softShadow(P+N*4e-3, Ld, tw);
      E += beamT(P,Ld,sqrt(ar*ar+SCAT_RAD*SCAT_RAD))*(Ei*(1.0-DIFF_FRAC))*rgb*cn*s;
    }
    E += areaLight(P,N,ext);
    // candles: point lights, inverse square, with their own soft shadows
    // (the two step candles cast soft shadows; the wall sconces light unshadowed, to keep the browser fast)
    if(uCandleOn>0.0){
      for(int k=0;k<NL;k++){
        vec3 v=LIGHT[k].xyz-P; float r2=max(dot(v,v),0.04), dist=sqrt(r2);
        float cn=max(dot(N,v)/dist,0.0);
        if(cn<=0.0) continue;
        float sh = k<NSH ? softShadow(P+N*0.03, v/dist, max(dist-0.06,0.0)) : 1.0;
        E += CANDLE_RGB*(uCandleOn*LIGHT[k].w*1e-5)*cn/r2*sh;
      }
    }
    float fluxIn = (uSunE*max(-uSunDir.z,0.0)+mE*max(-uMoonDir.z,0.0)+0.5*uSkyE)
                 * 0.78*WIN_W*WIN_H * dot(uMeanTau,vec3(1.0))/3.0;
    // normalise the tint to unit MEAN, not unit max: dividing by the peak
    // channel quietly removed ~20% of the ambient luminance and made the
    // browser preview darker than the offline renderer.
    vec3 tint = uMeanTau/max(dot(uMeanTau,vec3(1.0))/3.0, 1e-6);
    vec3 amb = tint*(uAmbK*fluxIn*(0.6/0.4)/AREA_TOT)*ao;
    float cdSum=0.0;
    for(int k=0;k<NL;k++) cdSum+=LIGHT[k].w;
    amb += CANDLE_RGB*(uAmbK*4.0*PI*uCandleOn*cdSum*1e-5*(0.6/0.4)/AREA_TOT)*ao;
    radiance = (cover ? LEAD_ALB : albedoAt(P,mid,N))*(E+amb)/PI;

    if(mid==0){
      vec3 R=vec3(D.x,-D.y,D.z);
      if(R.z<-1e-6){
        float tz=(0.0-P.z)/R.z;
        if(tz>0.0){
          vec2 q=winUV(P+tz*R);
          float cv=clamp(-D.y,0.0,1.0);
          float a2=GLOSS_AL*GLOSS_AL;
          float Fr=0.04+0.96*pow(1.0-cv,5.0);
          Fr*=clamp(2.0*cv/max(cv+sqrt(a2+(1.0-a2)*cv*cv),1e-6),0.0,1.0);
          float blur=GLOSS_R*tz;
          vec3 s=vec3(0.0); float ws=0.0;
          for(int k=0;k<32;k++){
            if(k>=24) break;
            float rr=sqrt((float(k)+0.5)/24.0), a=GOLD*float(k);
            float w=exp(-2.0*rr*rr);
            s += w*glassAt(q+vec2(rr*cos(a)*blur/(WX1-WX0),
                                  rr*sin(a)*blur*GLOSS_A/(WY1-WY0))).rgb;
            ws += w;
          }
          float ks=GLOSS*Fr;
          radiance = radiance*(1.0-ks) + (s/ws)*extMean*ks;
        }
      }
    }
  }
  if(cover) radiance = glassL + (1.0-gh.a)*radiance;
  if(VOTIVES && mid==8 && uCandleOn>0.0 && !cover)      // votive cups glow amber around the flame
    radiance += CANDLE_RGB*(uCandleOn*0.15*VOTIVE_CD*1e-5/(PI*0.028*0.028));
  if(uShaftSteps>0) radiance += shafts(D, min(t,20.0), gl_FragCoord.xy, ext);
  // the flames themselves: a small teardrop of ~12000 cd/m2, widened to at least a pixel
  if(uCandleOn>0.0){
    float pix=2.0*uTanX/uRes.x;
    for(int i=0;i<NL;i++){
      if(i>=NFL) break;
      vec3 pc=LIGHT[i].xyz;
      float ts=dot(pc-uEye,D);
      if(ts<=0.0 || ts>t+0.02) continue;
      vec3 q=uEye+ts*D-pc;
      float w=pix*length(pc-uEye)*0.7;
      float rx=sqrt(0.0065*0.0065+w*w), ryu=sqrt(0.020*0.020+w*w), ryd=sqrt(0.008*0.008+w*w);
      float ry=q.y>0.0 ? ryu : ryd;
      float e=exp(-2.0*(dot(q.xz,q.xz)/(rx*rx)+q.y*q.y/(ry*ry)))*(0.0065*0.020)/(rx*ryu);
      radiance += e*0.12*uCandleOn*(LIGHT[i].w/1.5)*vec3(1.0,0.86,0.62);
    }
    if(VOTIVES){                                   // the small votive flames (the tier lights above are lumped)
      float sz=sqrt(VOTIVE_CD/1.5);
      for(int i=0;i<NVF;i++){
        vec3 pc=VFLAME[i];
        float ts=dot(pc-uEye,D);
        if(ts<=0.0 || ts>t+0.02) continue;
        vec3 q=uEye+ts*D-pc;
        float w=pix*length(pc-uEye)*0.7;
        float rx=sqrt(0.0065*0.0065*sz*sz+w*w), ryu=sqrt(0.020*0.020*sz*sz+w*w), ryd=sqrt(0.008*0.008*sz*sz+w*w);
        float ry=q.y>0.0 ? ryu : ryd;
        float e=exp(-2.0*(dot(q.xz,q.xz)/(rx*rx)+q.y*q.y/(ry*ry)))*(0.0065*0.020*sz*sz)/(rx*ryu);
        radiance += e*0.12*uCandleOn*vec3(1.0,0.86,0.62);
      }
    }
  }
  fragColor=vec4(tonemap(radiance),1.0);
}`;
};
