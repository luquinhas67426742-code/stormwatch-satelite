"""Abre o site real num Chrome do GitHub (tamanho de celular), entra no satélite e mede downloads e tempo."""
import time, json, collections
from playwright.sync_api import sync_playwright
B="https://storm-watch-atlas-radar.pages.dev/"
with sync_playwright() as p:
    b=p.chromium.launch()
    for nome,vp,mob in (("celular",{'width':390,'height':844},True),("pc",{'width':1366,'height':800},False)):
        ctx=b.new_context(viewport=vp,device_scale_factor=2 if mob else 1,is_mobile=mob,has_touch=mob)
        ctx.add_init_script("localStorage.setItem('sw-lang','pt');localStorage.setItem('sw-tour-v3','1');localStorage.setItem('sw-tour-v1','1')")
        pg=ctx.new_page();reqs=[]
        def fin(r):
            try:
                rq=r.request;sz=0
                try:sz=len(r.body())
                except Exception:pass
                reqs.append((time.time(),rq.url,sz,r.status))
            except Exception:pass
        pg.on('response',fin)
        pg.goto(B,wait_until='domcontentloaded');pg.wait_for_timeout(6000)
        pg.evaluate("document.querySelector('.map-nav [data-view=satellite]')?.click()");pg.wait_for_timeout(1500)
        pg.evaluate("(()=>{const e=[...document.querySelectorAll('.sw-cont-label')].find(x=>/Sul/.test(x.textContent));e&&e.click()})()")
        t0=time.time();n0=len(reqs)
        marks=[]
        for k in range(60):
            pg.wait_for_timeout(1000)
            st=pg.evaluate("(()=>{const s=[...document.querySelectorAll('#frameSegs > *')];return [s.length,s.filter(e=>/ready|ok|loaded|done/.test(e.className)).length,s.map(e=>e.className).slice(0,3).join('|')]})()")
            sat=[r for r in reqs[n0:] if '/api/sathd' in r[1]]
            marks.append((k+1,st[0],st[1],len(sat),round(sum(r[2] for r in sat)/1e6,1)))
            if st[0] and st[1]>=st[0]:break
        print(f"== {nome}: (segundos, quadros, prontos, pedidos satélite, MB satélite)")
        for m in marks[::3]+[marks[-1]]:print("  ",m)
        print("   classes exemplo:",st[2])
        sat=[r for r in reqs[n0:] if '/api/sathd' in r[1]]
        by=collections.Counter();cnt=collections.Counter()
        for r in sat:
            k='raw' if 'raw' in r[1] else ('hl' if 'hl=1' in r[1] else ('rs' if 'rs=' in r[1] else 'outro'))
            by[k]+=r[2];cnt[k]+=1
        print("   por tipo:",{k:(cnt[k],round(by[k]/1e6,2)) for k in by})
        for r in sat[:6]:print("   ex",round(r[2]/1e3),'kB',r[1][len(B)-1:][:140])
        ctx.close()
    b.close()
