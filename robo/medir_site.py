"""Baixa o índice e alguns quadros reais do satélite (públicos, do próprio site) pra testar o desempenho no simulador."""
import os, requests, json
B="https://storm-watch-atlas-radar.pages.dev";S=requests.Session();os.makedirs("amostra",exist_ok=True)
j=S.get(B+"/api/sathd/index",timeout=30).json();json.dump(j,open("amostra/index.json","w"))
ver=j.get("ver","");fr=[f for f in j["frames"] if f.get("raw")][-8:]
for f in fr:
    for k in [f"frame-{f['stamp']}-z6-{ver}.pack",f"frame-{f['stamp']}-z9-raw{ver}.pack"]:
        r=S.get(f"{B}/api/sathd/img?k={k}",timeout=120);print(k,r.status_code,round(len(r.content)/1e6,2),"MB")
        if r.ok:open("amostra/"+k,"wb").write(r.content)
