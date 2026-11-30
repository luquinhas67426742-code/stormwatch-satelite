"""Sonda 4: HRDPS e RRFS."""
import re, datetime as dt, requests
S=requests.Session();S.headers["User-Agent"]="Inflow-robo (github actions)"
def get(u,**k):
    try:
        r=S.get(u,timeout=60,**k);print(" GET",r.status_code,u[:170]);return r if r.ok else None
    except Exception as e:print(" ERRO",u,e);return None
def ls(u):
    r=get(u);return [] if r is None else [x for x in re.findall(r'href="([^"?][^"]*)"',r.text) if not x.startswith('/')]
now=dt.datetime.now(dt.timezone.utc)
for day in [now,now-dt.timedelta(days=1)]:
    b=f"https://dd.weather.gc.ca/{day:%Y%m%d}/WXO-DD/model_hrdps/";l=ls(b);print(l)
    if not l:continue
    for a in l:
        l2=ls(b+a);print(" ",a,l2[:12])
        for c in l2[:3]:
            l3=ls(b+a+c);print("   ",c,l3[:12])
            if l3:
                l4=ls(b+a+c+l3[-1]);print("     ",l3[-1],l4[:12])
                if l4:
                    l5=ls(b+a+c+l3[-1]+l4[min(1,len(l4)-1)]);print("       ",len(l5));print("\n".join("        "+x for x in l5 if re.search(r"(TMP_AGL-2m|DPT_AGL-2m|WIND_AGL-10m|WDIR_AGL-10m|UGRD_AGL-10m|VGRD_AGL-10m|GUST|APCP|PRATE|CAPE|REF|PRMSL|MSL)",x,re.I))[:60])
    break
print("=== RRFS")
r=get(f"https://noaa-rrfs-pds.s3.amazonaws.com/?list-type=2&delimiter=/&prefix=")
if r is not None:print(re.findall(r"<Prefix>([^<]+)</Prefix>",r.text)[:20])
for p in ["rrfs_a/",f"rrfs_a/rrfs.{now:%Y%m%d}/",f"rrfs_a/rrfs.{(now-dt.timedelta(days=1)):%Y%m%d}/12/"]:
    r=get(f"https://noaa-rrfs-pds.s3.amazonaws.com/?list-type=2&delimiter=/&max-keys=40&prefix="+p)
    if r is not None:print(re.findall(r"<Prefix>([^<]+)</Prefix>",r.text)[:20],re.findall(r"<Key>([^<]+)</Key>",r.text)[:20])
