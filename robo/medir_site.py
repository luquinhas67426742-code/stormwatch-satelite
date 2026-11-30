"""Mede quanto demora pra baixar a animação inteira do satélite (como o celular faz)."""
import time, requests, struct, json
from concurrent.futures import ThreadPoolExecutor
B="https://storm-watch-atlas-radar.pages.dev"
S=requests.Session()
a=time.time();j=S.get(B+"/api/sathd/index",timeout=30).json();print("index",round((time.time()-a)*1000),"ms")
ver=j.get("ver","");fr=j["frames"]
print(len(fr),"quadros; com perda leve:",sum(1 for f in fr if f.get("lq")),"; raw:",sum(1 for f in fr if f.get("raw")))
def get(u):
    a=time.time();r=S.get(u,timeout=90);return r.status_code,len(r.content),time.time()-a,r.headers.get("cf-cache-status"),r.content
def lite(f):
    s,n,t,c,_=get(f"{B}/api/sathd/img?k=frame-{f['stamp']}-z6-{ver}.pack&hl=1&v=3400,5000,700,1300");return f["stamp"],s,round(n/1e6,2),round(t,2),c
for rodada in (1,2):
    a=time.time()
    with ThreadPoolExecutor(3) as ex: res=list(ex.map(lite,fr[-18:]))
    print(f"rodada {rodada}: 18 quadros (leve+tela) em {time.time()-a:.1f}s, total {sum(r[2] for r in res):.1f} MB")
    for r in res[:4]+res[-3:]: print("  ",r)
# raw: cabeçalho e pedaços
f=[x for x in fr if x.get("raw")][-1]
s,n,t,c,d=get(f"{B}/api/sathd/img?k=frame-{f['stamp']}-z9-raw{ver}.pack&hl=1")
print("raw hl",s,round(n/1e6,2),"MB",round(t,2),"s",c)
