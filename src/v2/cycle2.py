"""Living Light v2 - the 24-hour cycle video, with a burnt-in lighting read-out."""
import argparse, json, math, os, sys, time
import cv2, numpy as np, torch
HERE=os.path.dirname(os.path.abspath(__file__)); SRC=os.path.dirname(HERE); ROOT=os.path.dirname(SRC)
sys.path.insert(0,SRC); sys.path.insert(0,HERE)
import sunsky, render2 as R2
from scene2 import Scene2
F=cv2.FONT_HERSHEY_SIMPLEX

def phase_of(st):
    a=float(st["sun_alt"]); az=float(st["sun_az"])
    if a>30: return "MIDDAY"
    if a>10: return "MORNING" if az<180 else "AFTERNOON"
    if a>0:  return "SUNRISE" if az<180 else "SUNSET"
    if a>-6: return "DAWN" if az<180 else "DUSK"
    if a>-18: return "TWILIGHT"
    return "MOONLIT NIGHT" if float(st["moon_alt"])>0 else "DEEP NIGHT"

def fmt_lux(e):
    v=e*sunsky.LUX_REF
    if v>=1e4: return f"{v/1000:.0f} klx"
    if v>=1e3: return f"{v/1000:.1f} klx"
    if v>=1:   return f"{v:.1f} lx"
    if v>=1e-3:return f"{v:.3f} lx"
    return f"{v:.1e} lx"

def disc_visible(st,key,sc):
    e=sc.camera.eye; d=np.asarray(st[f"{key}_dir"],float)
    if float(st[f"{key}_E"])<=0 or d[2]>=0: return False
    s=-e[2]/d[2]
    if s<=0: return False
    x,y=e[0]+s*d[0], e[1]+s*d[1]
    return sc.wx0<x<sc.wx1 and sc.wy0<y<sc.wy1

class H264:
    """H.264 writer (ffmpeg via imageio-ffmpeg): far better than OpenCV's mp4v at the same size, and it plays in
    every browser. Takes BGR frames like cv2.VideoWriter."""
    def __init__(self,path,fps,size,crf):
        import imageio_ffmpeg
        self.g=imageio_ffmpeg.write_frames(path,size,fps=fps,codec="libx264",pix_fmt_in="rgb24",pix_fmt_out="yuv420p",
            quality=None,macro_block_size=8,ffmpeg_log_level="error",
            output_params=["-crf",str(crf),"-preset","slow","-tune","film","-profile:v","high","-movflags","+faststart"])
        self.g.send(None)
    def write(self,bgr): self.g.send(np.ascontiguousarray(bgr[...,::-1]))
    def release(self): self.g.close()

def clock(img,t):
    """Only the time of day, bottom-left, with a soft shadow so it reads on bright frames too."""
    h,w=img.shape[:2]; s=w/1280.0
    hh=int(t)%24; mm=int(round((t-int(t))*60))%60
    txt=f"{hh:02d}:{mm:02d}"; p=(int(26*s),h-int(28*s)); sz=1.1*s; th=max(1,int(round(1.6*s)))
    sh=np.zeros_like(img); cv2.putText(sh,txt,(p[0]+int(2*s),p[1]+int(2*s)),F,sz,(255,255,255),th+int(3*s),cv2.LINE_AA)
    sh=cv2.GaussianBlur(sh,(0,0),3*s).astype(np.float32)/255.0
    img[:]=(img.astype(np.float32)*(1-0.6*sh)).astype(np.uint8)
    cv2.putText(img,txt,p,F,sz,(245,245,245),th,cv2.LINE_AA)
    return img

def hud(img,st,t,mode,ev,sc,date):
    h,w=img.shape[:2]; s=w/1280.0
    ov=img.copy(); cv2.rectangle(ov,(0,h-int(84*s)),(w,h),(0,0,0),-1)
    cv2.addWeighted(ov,0.55,img,0.45,0,img)
    hh=int(t)%24; mm=int(round((t-int(t))*60))%60
    T=lambda p,txt,sz,col,th=1: cv2.putText(img,txt,p,F,sz*s,col,th,cv2.LINE_AA)
    T((int(26*s),h-int(44*s)),f"{hh:02d}:{mm:02d}",1.25,(255,255,255),2)
    T((int(150*s),h-int(46*s)),phase_of(st),0.52,(120,200,250))
    dom=str(st["dominant"]).upper()
    col={"SUN":(110,200,250),"MOON":(235,205,160),"SKY":(190,190,190)}[dom]
    extra=""
    if disc_visible(st,"sun",sc): extra="   SOLAR DISC IN THE WINDOW"
    elif disc_visible(st,"moon",sc): extra="   LUNAR DISC IN THE WINDOW"
    T((int(150*s),h-int(26*s)),f"dominant source: {dom}{extra}",0.46,col)
    rx=int(w-470*s)
    T((rx,h-int(56*s)),f"sun  {float(st['sun_alt']):+6.1f} alt {float(st['sun_az']):5.1f} az  {fmt_lux(float(st['sun_E'])):>9}",0.42,(200,200,200))
    T((rx,h-int(38*s)),f"moon {float(st['moon_alt']):+6.1f} alt {float(st['moon_az']):5.1f} az  {fmt_lux(float(st['moon_E'])):>9}",0.42,(200,200,200))
    inc=float(st["sun_E"])*float(st["sun_cos_window"])+float(st["moon_E"])*float(st["moon_cos_window"])+0.5*float(st["sky_E"])
    lbl="fixed exposure (physically comparable)" if mode=="fixed" else f"cinematic exposure +{ev:.1f} EV [artistic]"
    T((rx,h-int(20*s)),f"on the glass {fmt_lux(inc):>9}   {lbl}",0.42,(150,190,150) if mode=="fixed" else (150,170,230))
    y=h-int(72*s); x0,x1=int(26*s),w-int(26*s)
    cv2.line(img,(x0,y),(x1,y),(70,70,70),max(1,int(2*s)))
    pxp=int(x0+(x1-x0)*(t/24.0)); cv2.line(img,(pxp,y-int(6*s)),(pxp,y+int(6*s)),(255,255,255),max(1,int(2*s)))
    T((int(26*s),int(30*s)),"LIVING LIGHT  v2",0.55,(230,225,215))
    T((int(26*s),int(50*s)),f"KAIST Living Light | {sunsky.SITE['name']} | {'-'.join(str(x) for x in date)} | south-facing window",0.40,(150,148,142))
    return img

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--design",default="rose_celestial")
    ap.add_argument("--width",type=int,default=1280)
    ap.add_argument("--fps",type=int,default=30)
    ap.add_argument("--seconds",type=float,default=24.0)
    ap.add_argument("--date",default="equinox")
    ap.add_argument("--start",type=float,default=0.0,help="clock time of the first frame (h); the film runs 24 h from there")
    ap.add_argument("--ev-smooth",type=float,default=5.0,help="Gaussian smoothing of the cinematic exposure, minutes of day (0 = off)")
    ap.add_argument("--crf",type=int,default=15,help="H.264 quality (lower = better, 0 = old OpenCV mp4v writer)")
    ap.add_argument("--hud",choices=("full","clock","none"),default="full",help="full lighting read-out, only the time of day, or nothing (clean master; add the clock later with tools/film_clock.py)")
    ap.add_argument("--no-candles",action="store_true",help="leave the candles out (window light only)")
    a=ap.parse_args()
    dates={"equinox":(2026,3,20),"winter":(2026,12,21),"summer":(2026,6,21),"fullmoon":(2026,2,1)}
    date=dates[a.date]; site=dict(sunsky.SITE); site["date"]=date
    import scene2 as _S2
    sc=_S2.for_design(a.design); sc.camera.width=a.width; sc.camera.height=int(round(a.width*9/16))
    if a.no_candles: sc.candles=False
    glass=R2.Glass2(a.design)
    n=int(round(a.fps*a.seconds))
    vd=os.path.join(ROOT,"outputs","v2","video"); os.makedirs(vd,exist_ok=True)
    wr={}
    for mode in ("cinematic","fixed"):
        p=os.path.join(vd,f"{a.design}_v2_{a.date}{'_nocandles' if a.no_candles else ''}_{mode}.mp4")
        if a.crf>0:
            w=H264(p,a.fps,(sc.camera.width,sc.camera.height),a.crf)
        else:
            w=cv2.VideoWriter(p,cv2.VideoWriter_fourcc(*"mp4v"),a.fps,(sc.camera.width,sc.camera.height))
            assert w.isOpened(),p
        wr[mode]=(w,p)
    t0=time.time()
    # the clock runs on past midnight (t up to start+24), so the night is one continuous night
    ts=[a.start+24.0*i/n for i in range(n)]
    # cinematic exposure for every frame, then smoothed in time (centred, no lag): the meter reads the light on
    # the glass, which jumps when the sun's disc reaches the window, while the room's light changes smoothly
    evs=np.array([R2.cinematic_ev(sunsky.state(t,site),sc) for t in ts])
    if a.ev_smooth>0:
        sig=a.ev_smooth/60.0/(24.0/n); r=int(np.ceil(4*sig)); k=np.exp(-0.5*(np.arange(-r,r+1)/sig)**2); k/=k.sum()
        evs=np.convolve(np.pad(evs,r,mode="edge"),k,mode="valid")
    for i in range(n):
        t=ts[i]; st=sunsky.state(t,site)
        lin,_,_=R2.render(glass,st,sc,dict(shadow_samples=10,area_n=9))
        ev=float(evs[i])
        for mode in ("cinematic","fixed"):
            e=R2.EXPOSURE_FIXED*(2.0**(ev if mode=="cinematic" else 0.0))
            frame=R2.to_png(R2.tonemap(lin,e,night=R2.night_weight(st)))
            wr[mode][0].write(frame if a.hud=="none" else clock(frame,t) if a.hud=="clock" else hud(frame,st,t,mode,ev,sc,date))
        if i%60==0: print(f"  {i:4d}/{n} t={t:5.2f} {str(st['dominant']):>4} ({time.time()-t0:.0f}s)")
    for m,(w,p) in wr.items():
        w.release(); print(f"video -> {p} ({os.path.getsize(p)/1e6:.1f} MB)")
    print(f"total {time.time()-t0:.0f}s, peak GPU {torch.cuda.max_memory_allocated()/2**30:.2f} GiB")

if __name__=="__main__": main()
