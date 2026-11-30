"""Sonda 2: HRRR Alasca, HRDPS (Canadá), HiResW Porto Rico."""
import re, datetime as dt, requests
S=requests.Session();S.headers["User-Agent"]="Inflow-robo (github actions)"
def get(u,**k):
    try:
        r=S.get(u,timeout=60,**k);print(" GET",r.status_code,u[:160]);return r if r.ok else None
    except Exception as e:print(" ERRO",u,e);return None
now=dt.datetime.now(dt.timezone.utc)
print("=== HRRR Alaska")
d=now.strftime("%Y%m%d")
r=get(f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/?list-type=2&prefix=hrrr.{d}/alaska/&max-keys=60")
if r is not None:print("\n".join("  "+k for k in re.findall(r"<Key>([^<]+)</Key>",r.text)[:60]))
print("=== HRDPS")
r=get("https://dd.weather.gc.ca/")
if r is not None:print(re.findall(r'href="([^"]+)"',r.text)[:40])
for base in ["https://dd.weather.gc.ca/today/model_hrdps/continental/2.5km/","https://dd.weather.gc.ca/model_hrdps/continental/2.5km/","https://dd.weather.gc.ca/today/model_hrdps/","https://dd.weather.gc.ca/model_hrdps/"]:
    r=get(base)
    if r is not None:
        print(" ",re.findall(r'href="([^"]+)"',r.text)[:30])
        for hh in ("00","06","12","18"):
            r2=get(base+hh+"/")
            if r2 is not None:
                subs=re.findall(r'href="([^"?/][^"]*)"',r2.text);print("  sub",subs[:10])
                r3=get(base+hh+"/001/")
                if r3 is not None:
                    fs=re.findall(r'href="([^"]+\.grib2)"',r3.text);print("  arquivos",len(fs))
                    print("\n".join("   "+x for x in fs if re.search(r"(TMP|DPT|WIND|WDIR|UGRD|VGRD|GUST|APCP|PRATE|CAPE|REF|PRMSL|MSL)",x,re.I))[:80])
                break
        break
print("=== HiResW")
for back in range(0,2):
    dd=now-dt.timedelta(days=back)
    r=get(f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/hiresw/prod/hiresw.{dd:%Y%m%d}/")
    if r is not None:
        names=re.findall(r'href="([^"]+)"',r.text);print(" ",len(names));pr=[n for n in names if ".pr." in n or "pr.grib2" in n or "prico" in n];print(" PR:",pr[:5],pr[-5:]);print(" amostra",names[:15])
        cand=[n for n in names if n.endswith(".grib2") and ".pr" in n]
        if cand:
            rr=get(f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/hiresw/prod/hiresw.{dd:%Y%m%d}/"+sorted(cand)[-1]+".idx")
            if rr is not None:print("\n".join("   "+l for l in rr.text.splitlines() if re.search(r":(REFC|GUST|TMP:2 m|DPT:2 m|UGRD:10 m|VGRD:10 m|APCP|CAPE)",l)))
        break
