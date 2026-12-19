"""
Inflow · robô das grades de alta resolução (WRF e parecidos)
-------------------------------------------------------------
Cada "domínio" é uma caixa no mapa com um modelo regional de alta resolução, de fonte aberta:
  sam   · WRF do SMN Argentina, 4 km  (Sul da América do Sul)      licença CC BY 2.5 AR
  conus · HRRR da NOAA, 3 km (núcleo WRF-ARW) · EUA                 domínio público dos EUA
  ak    · HRRR Alasca da NOAA, 3 km                                  domínio público dos EUA
  can   · HRDPS do Canadá (ECCC), 2,5 km  (parecido com WRF)       Licença de Governo Aberto do Canadá
  cpt   · WRF do CPTEC/INPE, 7 km (América do Sul inteira)          dados públicos do INPE
O modelo vem na grade dele (Lambert, estereográfica, polo girado...). Aqui ele é passado para uma
grade lat/lon normal (vizinho mais próximo) e gravado no mesmo formato do mapa do tempo (wx2):
1 byte por ponto, campos comprimidos e juntados em pacotes no Cloudflare KV.

Uso: python robo/wrf_regional.py <dominio>
Segredos: CF_API_TOKEN, CF_ACCOUNT_ID, CF_KV_NAMESPACE
"""
import io, json, os, re, sys, time, datetime as dt
import numpy as np, requests

sys.path.insert(0, os.path.dirname(__file__))
from ecmwf import kv_put, kv_get_json, kv_delete  # noqa: E402
from wx_americas import ENC as ENC_WX, Packer, ranges_of, cloud_fields  # noqa: E402

VERSION = 2
TTL = 30 * 3600
ENC = {k: ENC_WX[k] for k in ("t", "td", "u", "v", "gust", "p", "cape", "pr", "tcc", "cl", "cv")}
VARS = list(ENC)

S = requests.Session()
S.headers["User-Agent"] = "Inflow-robo (github actions; site de meteorologia)"

def get(url, tries=3, **kw):
    for k in range(tries):
        try:
            r = S.get(url, timeout=120, **kw)
            if r.status_code == 404:
                return None
            if r.ok:
                return r
            print("   ", r.status_code, url[:120])
        except requests.RequestException as e:
            print("    erro", e.__class__.__name__, url[:120])
        time.sleep(2 * (k + 1))
    return None

def encode(name, a):
    e = ENC[name]
    a = np.asarray(a, dtype=np.float64)
    q = np.round((a - e["lo"]) / e["step"]) if e["kind"] == "lin" else np.round(np.sqrt(np.clip(a, 0, None)) * e["k"])
    q = np.where(np.isfinite(q), np.clip(q, 0, 254), 255)
    return q.astype(np.uint8)

def td_from_rh(tc, rh):
    rh = np.clip(rh, 1, 100)
    g = np.log(rh / 100) + 17.62 * tc / (243.12 + tc)
    return 243.12 * g / (17.62 - g)

# ---------------------------------------------------------------- grade lat/lon de saída
class Regrid:
    """Mapeia a grade do modelo (lats/lons 2D) para uma grade lat/lon normal (vizinho mais próximo)."""
    def __init__(self, lats, lons, box, res):
        from scipy.spatial import cKDTree
        n, s, w, e = box
        self.ny, self.nx = int(round((n - s) / res)) + 1, int(round((e - w) / res)) + 1
        la = np.radians(np.asarray(lats, dtype=np.float64).ravel())
        lo = np.radians(((np.asarray(lons, dtype=np.float64).ravel() + 180) % 360) - 180)
        xyz = np.c_[np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)]
        tla = np.radians(n - res * np.arange(self.ny))
        tlo = np.radians(w + res * np.arange(self.nx))
        TLA, TLO = np.meshgrid(tla, tlo, indexing="ij")
        txyz = np.c_[(np.cos(TLA) * np.cos(TLO)).ravel(), (np.cos(TLA) * np.sin(TLO)).ravel(), np.sin(TLA).ravel()]
        tree = cKDTree(xyz)
        # espaçamento típico do modelo: distância até o vizinho, numa amostra
        samp = xyz[:: max(1, len(xyz) // 2000)]
        dd, _ = tree.query(samp, k=2)
        step = float(np.median(dd[:, 1]))
        d, i = tree.query(txyz, k=1, workers=-1)
        self.idx = i.astype(np.int64)
        self.bad = d > max(2.2 * step, 1.2 * np.radians(res))
        self.size = len(xyz)
        print(f"   grade {self.ny}x{self.nx}, {self.bad.mean()*100:.0f}% fora do modelo")

    def __call__(self, a):
        a = np.asarray(a, dtype=np.float64).ravel()
        if a.size != self.size:
            raise ValueError("campo com tamanho diferente da grade")
        out = a[self.idx]
        out[self.bad] = np.nan
        return out.reshape(self.ny, self.nx)

# ---------------------------------------------------------------- GRIB2 (eccodes)
def read_grib(blob, want, tag="g"):
    """want: função(shortName, typeOfLevel, level, stepRange) -> nome nosso ou None.
    Devolve ({nome: valores 1D}, lats, lons, info de rotação do vento)."""
    import eccodes as ec
    path = f"/tmp/wrf-{tag}.grib2"
    with open(path, "wb") as f:
        f.write(blob)
    out, lats, lons, rot = {}, None, None, None
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                key = (ec.codes_get(gid, "shortName"), ec.codes_get(gid, "typeOfLevel"),
                       ec.codes_get(gid, "level"), str(ec.codes_get(gid, "stepRange")),
                       ec.codes_get(gid, "parameterNumber"), ec.codes_get(gid, "parameterCategory"))
                name = want(*key)
                if name is None or name in out:
                    continue
                vals = ec.codes_get_values(gid).astype(np.float64)
                miss = ec.codes_get(gid, "missingValue")
                vals[vals == miss] = np.nan
                out[name] = vals
                if lats is None:
                    lats = ec.codes_get_array(gid, "latitudes")
                    lons = ec.codes_get_array(gid, "longitudes")
                if name in ("u", "v") and rot is None:
                    gt = ec.codes_get(gid, "gridType")
                    rel = 0
                    try:
                        rel = ec.codes_get(gid, "uvRelativeToGrid")
                    except Exception:
                        pass
                    if rel:
                        if gt == "lambert":
                            rot = ("lambert", ec.codes_get(gid, "LoVInDegrees"), ec.codes_get(gid, "Latin1InDegrees"))
                        elif gt == "polar_stereographic":
                            rot = ("polar", ec.codes_get(gid, "orientationOfTheGridInDegrees"), 90.0)
                        else:
                            rot = (gt, None, None)
            finally:
                ec.codes_release(gid)
    return out, lats, lons, rot

def earth_wind(u, v, lons, rot):
    """Vento relativo à grade (Lambert/estereográfica) -> relativo à Terra."""
    if rot is None or rot[1] is None or u is None or v is None:
        return u, v
    kind, lov, lat1 = rot
    n = np.sin(np.radians(lat1)) if kind == "lambert" else 1.0
    dlon = ((np.asarray(lons) - lov + 180) % 360) - 180
    a = np.radians(dlon) * n
    c, s = np.cos(a), np.sin(a)
    return c * u + s * v, -s * u + c * v

# ---------------------------------------------------------------- HRRR (EUA e Alasca)
HRRR = "https://noaa-hrrr-bdp-pds.s3.amazonaws.com"
HRRR_FIELDS = {("GUST", "surface"): "gust", ("MSLMA", "mean sea level"): "p",
               ("TMP", "2 m above ground"): "t", ("DPT", "2 m above ground"): "td",
               ("UGRD", "10 m above ground"): "u", ("VGRD", "10 m above ground"): "v",
               ("CAPE", "surface"): "cape", ("APCP", "surface"): "pr",
               ("LCDC", "low cloud layer"): "lcc", ("MCDC", "middle cloud layer"): "mcc",
               ("HCDC", "high cloud layer"): "hcc", ("TCDC", "entire atmosphere"): "tcc"}

def hrrr_url(sub, run, fh):
    suf = ".ak" if sub == "alaska" else ""
    return f"{HRRR}/hrrr.{run:%Y%m%d}/{sub}/hrrr.t{run.hour:02d}z.wrfsfcf{fh:02d}{suf}.grib2"

def hrrr_latest(sub, last):
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    step = 3 if sub == "alaska" else 6
    base = now.replace(hour=now.hour - now.hour % step)
    for k in range(0, 6):
        run = base - dt.timedelta(hours=step * k)
        if get(hrrr_url(sub, run, last) + ".idx", tries=1) is not None:
            return run
        print("  HRRR", sub, run.strftime("%Y-%m-%d %Hz"), "ainda sem a hora", last)
    return None

def hrrr_step(sub, run, fh):
    r = get(hrrr_url(sub, run, fh) + ".idx")
    if r is None:
        return None
    lines = [l.split(":") for l in r.text.splitlines() if l.count(":") >= 6]
    parts, got, seq = [], set(), []
    for k, l in enumerate(lines):
        name = HRRR_FIELDS.get((l[3], l[4]))
        if name is None or name in got:
            continue
        if name == "pr" and not re.match(rf"{fh-1}-{fh} hour acc", l[5]):
            continue
        a = int(l[1]); b = int(lines[k + 1][1]) - 1 if k + 1 < len(lines) else None
        parts.append((a, b if b is not None else a + 30_000_000)); got.add(name); seq.append((a, name))
    blob = bytearray()
    for a, b in ranges_of(parts):
        rr = get(hrrr_url(sub, run, fh), headers={"Range": f"bytes={a}-{b}"})
        if rr is None:
            return None
        blob += rr.content
    names = iter([n for _, n in sorted(seq)])
    def want(*key):
        return next(names, None)
    f, lats, lons, rot = read_grib(bytes(blob), want, "hrrr")
    if not f:
        return None
    u, v = earth_wind(f.get("u"), f.get("v"), lons, rot)
    out = {"t": f.get("t", np.nan) - 273.15 if "t" in f else None, "td": f["td"] - 273.15 if "td" in f else None,
           "u": u, "v": v, "gust": f["gust"] * 3.6 if "gust" in f else None, "p": f["p"] / 100 if "p" in f else None,
           "cape": f.get("cape"), "pr": f.get("pr")}
    out["cl"], out["cv"] = cloud_fields(f)
    out["tcc"] = f.get("tcc")
    if out["pr"] is None and fh == 0:
        out["pr"] = np.zeros_like(lats)
    return out, lats, lons

def run_hrrr(dom, sub, box, res, label):
    last = 48 if sub != "alaska" else 48
    run = hrrr_latest(sub, last)
    if run is None:
        raise SystemExit("HRRR sem rodada completa agora.")
    hours = list(range(0, 19)) + list(range(21, last + 1, 3))
    def gen():
        for fh in hours:
            got = hrrr_step(sub, run, fh)
            if got is None:
                print("   hora", fh, "faltou"); continue
            yield fh, got
    return run, gen()

# ---------------------------------------------------------------- WRF do SMN Argentina (NetCDF no S3)
SMN = "https://smn-ar-wrf.s3.us-west-2.amazonaws.com"

def smn_url(run, fh):
    return f"{SMN}/DATA/WRF/DET/{run:%Y/%m/%d/%H}/WRFDETAR_01H_{run:%Y%m%d_%H}_{fh:03d}.nc"

def smn_latest():
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    base = now.replace(hour=now.hour - now.hour % 6)
    for k in range(0, 8):
        run = base - dt.timedelta(hours=6 * k)
        r = S.head(smn_url(run, 72), timeout=60)
        if r.ok:
            return run
        print("  SMN", run.strftime("%Y-%m-%d %Hz"), "ainda sem a hora 72")
    return None

def run_smn(dom, box, res, label):
    import h5py
    run = smn_latest()
    if run is None:
        raise SystemExit("WRF SMN sem rodada completa agora.")
    hours = list(range(0, 25)) + list(range(27, 73, 3))
    def gen():
        prev_pp, prev_h, lats, lons = None, None, None, None
        for fh in hours:
            r = get(smn_url(run, fh))
            if r is None:
                print("   hora", fh, "faltou"); prev_pp = None; continue
            h = h5py.File(io.BytesIO(r.content), "r")
            def var(n):
                if n not in h:
                    return None
                a = np.asarray(h[n][...], dtype=np.float64)
                a = a[0] if a.ndim == 3 else a
                a[np.abs(a) > 1e19] = np.nan
                return a
            if lats is None:
                lats, lons = np.asarray(h["lat"][...], dtype=np.float64), np.asarray(h["lon"][...], dtype=np.float64)
            pp = var("PP")
            pr = None
            if pp is not None:
                if fh == 0:
                    pr = np.zeros_like(pp)
                elif prev_pp is not None and prev_h is not None:
                    pr = np.clip((pp - prev_pp) / (fh - prev_h), 0, None)
            prev_pp, prev_h = pp, fh
            t, rh, spd, dr = var("T2"), var("HR2"), var("magViento10"), var("dirViento10")
            u = v = None
            if spd is not None and dr is not None:
                u, v = -spd * np.sin(np.radians(dr)), -spd * np.cos(np.radians(dr))
            out = {"t": t, "td": None if t is None or rh is None else np.minimum(td_from_rh(t, rh), t), "u": u, "v": v, "pr": pr}
            yield fh, (out, lats, lons)
    return run, gen()

# ---------------------------------------------------------------- HRDPS (Canadá)
DD = "https://dd.weather.gc.ca"
HRDPS_RE = {"t": r"_TMP_AGL-2m_", "td": r"_DPT_AGL-2m_", "spd": r"_WIND_AGL-10m_", "dir": r"_WDIR_AGL-10m_",
            "gust": r"_GUST_AGL-10m_", "apcp": r"_APCP_Sfc_", "p": r"_PRMSL_MSL_", "cape": r"_CAPE_"}

def hrdps_dir(run, fh):
    return f"{DD}/{run:%Y%m%d}/WXO-DD/model_hrdps/continental/2.5km/{run.hour:02d}/{fh:03d}/"

def hrdps_list(run, fh):
    r = get(hrdps_dir(run, fh), tries=2)
    if r is None:
        return []
    return [x for x in re.findall(r'href="([^"]+\.grib2)"', r.text) if "_MSC_HRDPS_" in x]

def hrdps_latest():
    now = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0)
    base = now.replace(hour=now.hour - now.hour % 6)
    for k in range(0, 8):
        run = base - dt.timedelta(hours=6 * k)
        if hrdps_list(run, 48):
            return run
        print("  HRDPS", run.strftime("%Y-%m-%d %Hz"), "ainda sem a hora 48")
    return None

def run_hrdps(dom, box, res, label):
    run = hrdps_latest()
    if run is None:
        raise SystemExit("HRDPS sem rodada completa agora.")
    hours = list(range(0, 49, 3))
    first = True
    def gen():
        nonlocal first
        prev_ap, prev_h = None, None
        for fh in hours:
            files = hrdps_list(run, fh)
            if first:
                print("   arquivos de exemplo:", [x for x in files if re.search("TMP_AGL-2m|CAPE|GUST|APCP|WIND_AGL-10m", x)][:8]); first = False
            pick = {}
            for k, rx in HRDPS_RE.items():
                c = [x for x in files if re.search(rx, x)]
                if k == "cape":
                    c = sorted(c, key=lambda x: (0 if "Sfc" in x or "ETAL" in x else 1, len(x)))
                if c:
                    pick[k] = c[0]
            raw, lats, lons = {}, None, None
            for k, fn in pick.items():
                r = get(hrdps_dir(run, fh) + fn.split("/")[-1])
                if r is None:
                    continue
                f, la, lo, _ = read_grib(r.content, lambda *a: "x", "hrdps")
                if "x" in f:
                    raw[k] = f["x"]
                    if lats is None:
                        lats, lons = la, lo
            if lats is None:
                print("   hora", fh, "faltou"); prev_ap = None; continue
            pr = None
            if "apcp" in raw:
                if fh == 0:
                    pr = np.zeros_like(raw["apcp"])
                elif prev_ap is not None:
                    pr = np.clip((raw["apcp"] - prev_ap) / (fh - prev_h), 0, None)
                prev_ap, prev_h = raw["apcp"], fh
            u = v = None
            if "spd" in raw and "dir" in raw:
                spd = raw["spd"] / 3.6 if np.nanmax(raw["spd"]) > 80 else raw["spd"]
                u, v = -spd * np.sin(np.radians(raw["dir"])), -spd * np.cos(np.radians(raw["dir"]))
            def kelv(a):
                return None if a is None else (a - 273.15 if np.nanmean(a) > 150 else a)
            g = raw.get("gust")
            out = {"t": kelv(raw.get("t")), "td": kelv(raw.get("td")), "u": u, "v": v,
                   "gust": None if g is None else (g * 3.6 if np.nanmax(g) < 120 else g),
                   "p": None if raw.get("p") is None else (raw["p"] / 100 if np.nanmean(raw["p"]) > 5000 else raw["p"]),
                   "cape": raw.get("cape"), "pr": pr}
            yield fh, (out, lats, lons)
    return run, gen()


# ---------------------------------------------------------------- WRF do CPTEC/INPE (América do Sul, 7 km, GRIB2 com inventário)
CPT = "https://dataserver.cptec.inpe.br/dataserver_modelos/wrf/ams_07km/brutos"
CPT_FIELDS = {("TMP", "2 m above ground"): "t", ("DPT", "2 m above ground"): "td",
              ("UGRD", "10 m above ground"): "u", ("VGRD", "10 m above ground"): "v",
              ("GUST", "surface"): "gust", ("PRMSL", "mean sea level"): "p", ("CAPE", "surface"): "cape",
              ("APCP", "surface"): "acc", ("LCDC", "low cloud layer"): "lcc", ("MCDC", "middle cloud layer"): "mcc",
              ("HCDC", "high cloud layer"): "hcc", ("TCDC", "entire atmosphere (considered as a single layer)"): "tcc"}
CPT_LAST = 120

def cpt_url(run, fh, ext="grib2"):
    v = run + dt.timedelta(hours=fh)
    return f"{CPT}/{run:%Y/%m/%d/%H}/WRF_cpt_07KM_{run:%Y%m%d%H}_{v:%Y%m%d%H}.{ext}"

def cpt_latest():
    today = dt.datetime.now(dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for k in range(0, 3):
        run = today - dt.timedelta(days=k)
        if get(cpt_url(run, CPT_LAST, "inv"), tries=1) is not None:
            return run
        print("  CPTEC", run.strftime("%Y-%m-%d %Hz"), "ainda sem a hora", CPT_LAST)
    return None

def cpt_step(run, fh):
    r = get(cpt_url(run, fh, "inv"))
    if r is None:
        return None
    lines = [l.split(":") for l in r.text.splitlines() if l.count(":") >= 6]
    parts, got, seq = [], set(), []
    for k, l in enumerate(lines):
        name = CPT_FIELDS.get((l[3], l[4]))
        if name is None or name in got:
            continue
        a = int(l[1]); b = int(lines[k + 1][1]) - 1 if k + 1 < len(lines) else a + 30_000_000
        parts.append((a, b)); got.add(name); seq.append((a, name))
    if not parts:
        return None
    blob = bytearray()
    for a, b in ranges_of(parts):
        rr = get(cpt_url(run, fh), headers={"Range": f"bytes={a}-{b}"})
        if rr is None:
            return None
        blob += rr.content
    names = iter([n for _, n in sorted(seq)])
    def want(*key):
        return next(names, None)
    f, lats, lons, rot = read_grib(bytes(blob), want, "cpt")
    if not f:
        return None
    return f, lats, lons

def run_cptec(dom, box, res, label):
    run = cpt_latest()
    if run is None:
        raise SystemExit("WRF CPTEC sem rodada completa agora.")
    hours = list(range(0, 25)) + list(range(27, 73, 3)) + list(range(78, CPT_LAST + 1, 6))
    def gen():
        prev_acc, prev_h = None, None
        for fh in hours:
            got = cpt_step(run, fh)
            if got is None:
                print("   hora", fh, "faltou"); prev_acc = None; continue
            f, lats, lons = got
            acc = f.get("acc"); pr = None
            if fh == 0:
                pr = np.zeros_like(lats, dtype=np.float64); acc = acc if acc is not None else pr
            elif acc is not None and prev_acc is not None:
                pr = np.clip((acc - prev_acc) / (fh - prev_h), 0, None)
            if acc is not None:
                prev_acc, prev_h = acc, fh
            k = lambda n: None if f.get(n) is None else f[n] - 273.15
            out = {"t": k("t"), "td": k("td"), "u": f.get("u"), "v": f.get("v"),
                   "gust": None if f.get("gust") is None else f["gust"] * 3.6,
                   "p": None if f.get("p") is None else f["p"] / 100, "cape": f.get("cape"), "pr": pr, "tcc": f.get("tcc")}
            out["cl"], out["cv"] = cloud_fields(f)
            yield fh, (out, lats, lons)
    return run, gen()

# ---------------------------------------------------------------- domínios
DOMAINS = {
    "sam":   {"label": "WRF SMN Argentina · 4 km", "model": "WRF-ARW (SMN Argentina)", "box": (-12.0, -56.0, -82.0, -36.0), "res": 0.05,
              "credit": "WRF do Servicio Meteorológico Nacional (Argentina), CC BY 2.5 AR", "run": run_smn},
    "conus": {"label": "HRRR · EUA · 3 km", "model": "HRRR (núcleo WRF-ARW, NOAA)", "box": (53.0, 21.0, -134.0, -60.0), "res": 0.05,
              "credit": "NOAA HRRR (domínio público dos EUA)", "run": lambda d, b, r, l: run_hrrr(d, "conus", b, r, l)},
    "ak":    {"label": "HRRR · Alasca · 3 km", "model": "HRRR Alasca (núcleo WRF-ARW, NOAA)", "box": (73.0, 47.0, -180.0, -125.0), "res": 0.08,
              "credit": "NOAA HRRR (domínio público dos EUA)", "run": lambda d, b, r, l: run_hrrr(d, "alaska", b, r, l)},
    "can":   {"label": "HRDPS · Canadá · 2,5 km", "model": "HRDPS (ECCC, Canadá)", "box": (72.0, 38.0, -150.0, -48.0), "res": 0.06,
              "credit": "Environnement et Changement climatique Canada (HRDPS), Licença de Governo Aberto – Canadá", "run": run_hrdps},
    "cpt":   {"label": "WRF CPTEC/INPE · 7 km", "model": "WRF-ARW (CPTEC/INPE)", "box": (12.0, -56.0, -90.0, -30.0), "res": 0.07,
              "credit": "WRF do CPTEC/INPE (dados públicos do INPE)", "run": run_cptec},
}

def main():
    dom = sys.argv[1]
    D = DOMAINS[dom]
    t00 = time.time()
    run, steps_iter = D["run"](dom, D["box"], D["res"], D["label"])
    stamp = run.strftime("%Y%m%d%H")
    ikey = f"wrf-{dom}-index.json"
    old = kv_get_json(ikey)
    if old and old.get("stamp") == stamp and old.get("version") == VERSION and not os.environ.get("FORCE"):
        print(dom, "rodada", stamp, "já está no KV."); return
    print(dom, D["label"], "rodada", stamp)
    packer, steps, grid, have = Packer(stamp), [], None, set()
    for fh, (fields, lats, lons) in steps_iter:
        t0 = time.time()
        if grid is None:
            grid = Regrid(lats, lons, D["box"], D["res"])
        blk = {}
        for name in VARS:
            a = fields.get(name)
            if a is None:
                continue
            try:
                g = grid(a)
            except ValueError:
                print("   ", name, "tamanho diferente, pulei"); continue
            blk[name] = packer.add(encode(name, g)); have.add(name)
            if fh in (12, 24) and np.isfinite(g).any():
                print(f"      {name:5s} min {np.nanmin(g):8.1f}  p50 {np.nanpercentile(g,50):8.1f}  p99 {np.nanpercentile(g,99):8.1f}  max {np.nanmax(g):8.1f}")
        valid = int((run + dt.timedelta(hours=fh)).timestamp() * 1000)
        steps.append({"t": valid, "tier": 0, "h": fh, "b": blk})
        print(f"   {fh:3d} h · {len(blk)} campos · {time.time()-t0:.0f}s")
    if len(steps) < 6:
        raise SystemExit("Faltaram horas demais; tenta de novo depois.")
    n, s, w, e = D["box"]
    tiers = [{"model": D["model"], "label": D["label"], "res": D["res"], "north": n, "west": w, "ny": grid.ny, "nx": grid.nx}]
    chunks = packer.close()
    keys = []
    for k, c in enumerate(chunks):
        key = f"wrf-{dom}-{stamp}-{k}.bin"
        kv_put(key, c, "application/octet-stream", TTL)
        keys.append(key)
        print("  pacote", key, f"{len(c)/1e6:.1f} MB")
    index = {"version": VERSION, "dom": dom, "stamp": stamp, "run": int(run.timestamp() * 1000), "made": int(time.time() * 1000),
             "keys": keys, "tiers": tiers, "enc": ENC, "vars": [v for v in VARS if v in have], "steps": steps,
             "box": {"n": n, "s": s, "w": w, "e": e}, "label": D["label"], "model": D["model"], "source": D["credit"]}
    kv_put(ikey, json.dumps(index, separators=(",", ":")), "application/json")
    if old and old.get("stamp") != stamp:
        for k in old.get("keys", []):
            kv_delete(k)
    print(f"Pronto {dom}: {len(steps)} horas, campos {sorted(have)}, {sum(map(len, chunks))/1e6:.1f} MB, {time.time()-t00:.0f}s")

if __name__ == "__main__":
    main()
