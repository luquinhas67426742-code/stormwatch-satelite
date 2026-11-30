"""Sonda 3."""
import re, datetime as dt, requests, collections
S=requests.Session();S.headers["User-Agent"]="Inflow-robo (github actions)"
def get(u,**k):
    try:
        r=S.get(u,timeout=60,**k);print(" GET",r.status_code,u[:160]);return r if r.ok else None
    except Exception as e:print(" ERRO",u,e);return None
now=dt.datetime.now(dt.timezone.utc);y=now-dt.timedelta(days=1)
print("=== HRRR Alaska")
r=get(f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/?list-type=2&prefix=hrrr.{y:%Y%m%d}/alaska/hrrr.t18z.wrfsfc&max-keys=80")
if r is not None:print("\n".join("  "+k for k in re.findall(r"<Key>([^<]+)</Key>",r.text)[:80]))
print("=== HRDPS")
for p in [f"{now:%Y%m%d}/",f"{y:%Y%m%d}/"]:
    r=get("https://dd.weather.gc.ca/"+p)
    if r is not None:
        print(" ",re.findall(r'href="([^"?][^"]*)"',r.text)[:30])
        r=get("https://dd.weather.gc.ca/"+p+"WXO-DD/")
        if r is not None:
            l=re.findall(r'href="([^"?][^"]*)"',r.text);print("  WXO-DD:",[x for x in l if 'model' in x][:40])
            for hp in ["WXO-DD/model_hrdps/continental/2.5km/","WXO-DD/model_hrdps/continental/"]:
                r=get("https://dd.weather.gc.ca/"+p+hp)
                if r is not None:
                    print("   ",re.findall(r'href="([^"?][^"]*)"',r.text)[:20])
                    for hh in ("18","12","06","00"):
                        r2=get("https://dd.weather.gc.ca/"+p+hp+hh+"/001/")
                        if r2 is not None:
                            fs=re.findall(r'href="([^"]+\.grib2)"',r2.text);print("   arquivos",len(fs))
                            print("\n".join("    "+x for x in fs if re.search(r"(TMP_AGL-2m|DPT_AGL-2m|WIND_AGL-10m|WDIR_AGL-10m|UGRD_AGL-10m|VGRD_AGL-10m|GUST|APCP|PRATE|CAPE|REF|PRMSL|MSL)",x,re.I))[:60])
                            break
                    break
        break
print("=== HiResW")
r=get(f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/hiresw/prod/hiresw.{y:%Y%m%d}/")
if r is not None:
    names=re.findall(r'href="([^"]+)"',r.text)
    c=collections.Counter(re.sub(r"\.f\d+\.","..",n.split("/")[-1]) for n in names if n.endswith(".grib2"))
    print("\n".join(f"   {k} {v}" for k,v in sorted(c.items())))
