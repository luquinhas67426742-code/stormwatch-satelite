"""Mede quanto o site demora pra entregar os campos do mapa do tempo (roda no GitHub Actions)."""
import time, requests, json, random
B="https://storm-watch-atlas-radar.pages.dev"
S=requests.Session()
def t(u):
    a=time.time();r=S.get(u,timeout=60);d=time.time()-a
    print(f"{d*1000:7.0f} ms  {r.status_code}  {len(r.content)/1024:8.1f} kB  cf-cache={r.headers.get('cf-cache-status','-')}  {u[len(B):][:90]}");return r
for api,pre in (("/api/wx2/index","/api/wx2/f?"),("/api/wrf/index?d=conus","/api/wrf/f?d=conus&"),("/api/wrf/index?d=sam","/api/wrf/f?d=sam&")):
    r=t(B+api)
    try:j=r.json()
    except Exception:print("  sem índice");continue
    if "steps" not in j:print(" ",str(j)[:120]);continue
    st=j["steps"];print("  horas",len(st),"pacotes",len(j.get("keys",[])))
    sis=random.sample(range(len(st)),min(6,len(st)))
    for si in sis:
        for v in ("u","v","t"):
            if v in st[si]["b"]:t(B+f"{pre}r={j['stamp']}&s={si}&v={v}")
    print("  -- de novo (cache):")
    for si in sis[:3]:t(B+f"{pre}r={j['stamp']}&s={si}&v=t")
