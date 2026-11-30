"""Sonda: descobre formato/variáveis das fontes de WRF (rodar só no GitHub Actions)."""
import re, datetime as dt, requests, io, sys
S=requests.Session();S.headers["User-Agent"]="Inflow-robo (github actions)"
def get(u,**k):
    try:
        r=S.get(u,timeout=60,**k);print(" GET",r.status_code,u[:150]);return r if r.ok else None
    except Exception as e:print(" ERRO",u,e);return None
now=dt.datetime.now(dt.timezone.utc)
print("=== SMN WRF (S3 smn-ar-wrf)")
for back in range(0,3):
    d=now-dt.timedelta(days=back)
    pre=f"DATA/WRF/DET/{d:%Y/%m/%d}/"
    r=get("https://smn-ar-wrf.s3.us-west-2.amazonaws.com/?list-type=2&delimiter=/&prefix="+pre)
    if r is None:continue
    cps=re.findall(r"<Prefix>([^<]+)</Prefix>",r.text);print(" pastas",cps[:10])
    if len(cps)>1:
        last=sorted(cps)[-1]
        r2=get("https://smn-ar-wrf.s3.us-west-2.amazonaws.com/?list-type=2&prefix="+last)
        ks=re.findall(r"<Key>([^<]+)</Key>",r2.text);sz=re.findall(r"<Size>(\d+)</Size>",r2.text)
        print(" arquivos",len(ks));[print("  ",k,s) for k,s in list(zip(ks,sz))[:8]];[print("  ",k,s) for k,s in list(zip(ks,sz))[-4:]]
        f=[k for k in ks if "01H" in k and k.endswith("_012.nc")] or [k for k in ks if k.endswith(".nc")]
        if f:
            b=get("https://smn-ar-wrf.s3.us-west-2.amazonaws.com/"+f[0])
            if b is not None:
                import h5py
                h=h5py.File(io.BytesIO(b.content),"r")
                def show(n,o):
                    if isinstance(o,h5py.Dataset):print("   var",n,o.shape,o.dtype,{a:(str(o.attrs[a])[:60]) for a in list(o.attrs)[:6]})
                h.visititems(show);print("   attrs",{a:str(h.attrs[a])[:80] for a in list(h.attrs)[:30]})
        break
print("=== HRRR CONUS / Alaska")
for back in range(0,2):
    d=now-dt.timedelta(hours=back*3+2);hh=d.hour
    for sub,suf in (("conus",""),("alaska",".ak")):
        u=f"https://noaa-hrrr-bdp-pds.s3.amazonaws.com/hrrr.{d:%Y%m%d}/{sub}/hrrr.t{hh:02d}z.wrfsfcf01{suf}.grib2.idx"
        r=get(u)
        if r is not None:
            want=[l for l in r.text.splitlines() if re.search(r":(REFC|GUST|TMP:2 m|DPT:2 m|UGRD:10 m|VGRD:10 m|APCP|CAPE|PRATE|MSLMA|PRMSL)",l)]
            print("\n".join("   "+l for l in want[:30]))
print("=== HRDPS")
for hh in ("00","06","12","18"):
    r=get(f"https://dd.weather.gc.ca/model_hrdps/continental/2.5km/{hh}/001/")
    if r is not None:
        fs=re.findall(r'href="([^"]+\.grib2)"',r.text);print(" ",len(fs));print("\n".join("   "+x for x in fs[:400] if re.search(r"(TMP_AGL-2m|DPT_AGL-2m|WIND_AGL-10m|WDIR_AGL-10m|UGRD_AGL-10m|VGRD_AGL-10m|GUST|APCP|PRATE|CAPE|REFD|REFC|PRMSL|MSL|Reflect|ReflEq)",x)));break
r=get("https://dd.weather.gc.ca/")
print("=== HiResW PR / NAM nest PR")
for back in range(0,2):
    d=now-dt.timedelta(days=back)
    r=get(f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/hiresw/prod/hiresw.{d:%Y%m%d}/")
    if r is not None:
        fs=sorted(set(re.findall(r'href="(hiresw\.t\d\dz\.arw_[^"]+\.pr\.grib2)"',r.text)));print(" ",len(fs),fs[:3],fs[-3:])
        if fs:
            rr=get(f"https://nomads.ncep.noaa.gov/pub/data/nccf/com/hiresw/prod/hiresw.{d:%Y%m%d}/"+fs[-1]+".idx")
            if rr is not None:print("\n".join("   "+l for l in rr.text.splitlines() if re.search(r":(REFC|GUST|TMP:2 m|DPT:2 m|UGRD:10 m|VGRD:10 m|APCP|CAPE)",l)))
        break
