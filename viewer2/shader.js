// Living Light v2 - WebGL2 fragment shader.
// Mirrors src/v2/sdf2.py and src/v2/render2.py. Every constant comes from
// scene_data.js, which src/v2/export2.py generates from scene2.py.
window.LLShader = function (C) {
  const W = C.scene, cam = W.camera;
  const F = v => Number(v).toFixed(5);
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
uniform sampler2D uGlass, uSurf;
uniform int   uShadowSteps, uMarchSteps, uBeamSamples, uAreaN;

const float HW=${F(W.half_width)}, YS=${F(W.springing)}, RISE=${F(W.rise)};
const float APEX=${F(W.apex)}, ARC_C=${F(W.arc_c)}, ARC_R=${F(W.arc_R)};
const float DEPTH=${F(W.depth)}, WT=${F(W.wall_thickness)};
const float WX0=${F(W.window_rect[0])}, WY0=${F(W.window_rect[1])};
const float WX1=${F(W.window_rect[2])}, WY1=${F(W.window_rect[3])};
const float WIN_W=${F(W.win_w)}, WIN_H=${F(W.win_h)}, WIN_CX=${F(W.win_cx)};
const float SUR_W=${F(W.surround_w)}, SUR_D=${F(W.surround_d)};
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
float sdBox3(vec3 p, vec3 c, vec3 h){
  vec3 d=abs(p-c)-h;
  return length(max(d,0.0))+min(max(d.x,max(d.y,d.z)),0.0);
}

// ---------------- the chapel: negative inside the air ---------------- //
float airSDF(vec3 p){
  float d = max(vault2d(p.x,p.y), max(-p.z, p.z-DEPTH));
  // the aperture slab overlaps the nave; merely touching at z=0 would seal it
  d = min(d, max(lancet2d(p.x,p.y), max(-(p.z+WT), p.z-0.6)));
  d = min(d, max(lancet2d(p.x,p.y)-SUR_W, max(-(p.z+0.02), p.z-SUR_D)));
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
  if(p.z<SUR_D+0.02 && l<SUR_W+0.03 && l>-0.02) mid=3;
  if(p.z<-0.01) mid=4;
  return mid;
}
vec3 albedoAt(vec3 p, int mid){
  vec3 a = mid==0 ? ALB_FLOOR : (mid==1 ? ALB_WALL : (mid==2 ? ALB_VAULT : ALB_STONE));
  if(mid==0){
    vec2 g=fract(p.xz/0.78);
    float j=(g.x<0.030||g.x>0.970||g.y<0.030||g.y>0.970)?1.0:0.0;
    float m=0.90+0.10*sin(p.x*3.1)*cos(p.z*2.3);
    a *= m*(1.0-0.42*j);
  } else if(mid==1||mid==2){
    float b=fract(p.y/0.58);
    a *= 1.0-0.14*((b<0.028||b>0.972)?1.0:0.0);
  }
  return a;
}

// ---------------- glass ---------------- //
vec3 srgbToLin(vec3 c){
  return mix(c/12.92, pow((c+0.055)/1.055, vec3(2.4)), step(vec3(0.04045), c));
}
vec2 winUV(vec3 p){ return vec2((p.x-WX0)/(WX1-WX0), (p.y-WY0)/(WY1-WY0)); }
vec4 glassAt(vec2 uv){
  if(uv.x<0.0||uv.x>1.0||uv.y<0.0||uv.y>1.0) return vec4(0.0);
  vec4 t=texture(uGlass, vec2(uv.x,1.0-uv.y));
  return vec4(srgbToLin(t.rgb)*t.a, t.a);
}
vec4 surfAt(vec2 uv){
  if(uv.x<0.0||uv.x>1.0||uv.y<0.0||uv.y>1.0) return vec4(0.5,0.5,0.0,0.0);
  return texture(uSurf, vec2(uv.x,1.0-uv.y));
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
vec3 tonemap(vec3 lin){
  vec3 x=max(lin*uExposure,0.0);
  float L=max(dot(x,LUM),1e-8);
  float Lt=aces(vec3(L)).x;
  vec3 c=x/L;
  float w=pow(clamp((Lt-0.80)/0.20,0.0,1.0),2.0);
  vec3 y=clamp(Lt*mix(c,vec3(1.0),w),0.0,1.0);
  return mix(y*12.92, 1.055*pow(y,vec3(1.0/2.4))-0.055, step(vec3(0.0031308),y));
}

void main(){
  vec2 uv=(gl_FragCoord.xy/uRes)*2.0-1.0;
  vec3 D=normalize(uFwd+uRight*(uv.x*uTanX)+uUp*(uv.y*uTanY));
  float mE=uMoonE*uMoonOn;

  float tArch=march(uEye,D);
  float tGlass = D.z<-1e-6 ? -uEye.z/D.z : 1e9;
  vec3 Qg=uEye+tGlass*D;
  vec4 gh=glassAt(winUV(Qg));
  vec4 sh=surfAt(winUV(Qg));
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

  vec3 radiance;
  if(seesGlass){
    vec3 Qo = uEye + ((-WT-uEye.z)/D.z)*D;
    bool exits = surfAt(winUV(Qo)).a>0.5;
    float scat = sh.b*uGlassScatter;
    vec3 Lth = exits ? mix(skyRadiance(D), extMean, scat) : extMean*0.16;
    vec3 gn = normalize(vec3((sh.r-0.5)*2.0*WAVE, (sh.g-0.5)*2.0*WAVE, 1.0));
    float cosv = clamp(-dot(D,gn),0.0,1.0);
    float Fr = 0.0426+0.9574*pow(1.0-cosv,5.0);
    vec3 roomL = extMean*0.05;
    radiance = gh.rgb*Lth*(1.0-Fr) + Fr*roomL*GLASS_SPEC;
  } else {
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
    float fluxIn = (uSunE*max(-uSunDir.z,0.0)+mE*max(-uMoonDir.z,0.0)+0.5*uSkyE)
                 * 0.78*WIN_W*WIN_H * dot(uMeanTau,vec3(1.0))/3.0;
    // normalise the tint to unit MEAN, not unit max: dividing by the peak
    // channel quietly removed ~20% of the ambient luminance and made the
    // browser preview darker than the offline renderer.
    vec3 tint = uMeanTau/max(dot(uMeanTau,vec3(1.0))/3.0, 1e-6);
    vec3 amb = tint*(uAmbK*fluxIn*(0.6/0.4)/AREA_TOT)*ao;
    radiance = albedoAt(P,mid)*(E+amb)/PI;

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
  fragColor=vec4(tonemap(radiance),1.0);
}`;
};
