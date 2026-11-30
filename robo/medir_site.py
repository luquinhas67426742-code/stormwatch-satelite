"""Mede o satélite HD do site (tamanhos e tempos)."""
import time, requests, json
B="https://storm-watch-atlas-radar.pages.dev"
S=requests.Session()
def t(u):
    a=time.time();r=S.get(u,timeout=60);d=time.time()-a
    print(f"{d*1000:7.0f} ms  {r.status_code}  {len(r.content)/1024:8.1f} kB  cache={r.headers.get('cf-cache-status','-')}  {u[len(B):][:110]}");return r
j=t(B+"/api/sathd/index").json()
fr=j.get("frames",[]);print("quadros",len(fr));print("chaves do índice",[k for k in j if k!='frames'])
print(json.dumps({k:v for k,v in j.items() if k!='frames'})[:1500])
for f in fr[:2]+fr[-2:]:print(json.dumps(f)[:300])
