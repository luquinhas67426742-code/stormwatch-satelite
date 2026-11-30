"""Compara o tamanho da imagem leve (hl=1) e de uma área de tela entre quadros antigos (sem perda) e novos (com perda)."""
import time, requests
B="https://storm-watch-atlas-radar.pages.dev"
S=requests.Session()
j=S.get(B+"/api/sathd/index",timeout=30).json();ver=j.get("ver","");fr=j["frames"]
def m(st,extra=""):
    u=f"{B}/api/sathd/img?k=frame-{st}-z6-{ver}.pack&hl=1{extra}";a=time.time();r=S.get(u,timeout=60)
    return r.status_code,round(len(r.content)/1e6,2),round((time.time()-a)*1000)
for f in [fr[-3],fr[-2],fr[-1]]:
    # tela de celular sobre o Sul do Brasil, mais ou menos (pixels do pacote z6)
    print(f["stamp"],"leve:",m(f["stamp"]),"leve+tela:",m(f["stamp"],"&v=3400,5000,700,1300"))
