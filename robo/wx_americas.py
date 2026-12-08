"""
Inflow · robô do mapa do tempo das Américas
-------------------------------------------
Monta o mapa da aba Tempo (Américas inteiras) com o modelo mais detalhado nas primeiras
horas e modelos mais grossos mais longe:
  * 0–144 h  · ECMWF IFS 0,25°  (de 3 em 3 h)
  * 150–240 h · ECMWF IFS 0,5°  (de 6 em 6 h)
  * 240–384 h · NOAA GFS 1°     (de 12 em 12 h)
Licenças: ECMWF open data (CC BY 4.0, pode usar em site com anúncio citando o ECMWF);
GFS é da NOAA (domínio público dos EUA).

Campos de cada hora (1 byte por ponto, 255 = sem dado):
  t (temperatura 2 m), td (ponto de orvalho 2 m), u/v (vento 10 m), gust (rajada),
  p (pressão ao nível do mar), cape, shear (cisalhamento 10 m→500 hPa, ~0–6 km),
  pr (chuva mm/h), lt (chance de tempestade com raios, estimada), sv (potencial de
  tempestade severa, estimado). lt e sv são índices calculados aqui a partir de CAPE,
  chuva e cisalhamento: não são raios medidos.

Cada campo vai comprimido (zlib) e os campos são juntados em poucos pacotes grandes
(até ~20 MB) no Cloudflare KV, para gastar poucas gravações: ~6 por rodada, 2 rodadas
por dia. O worker do site recorta só o campo pedido.
Variáveis (segredos do GitHub): CF_API_TOKEN, CF_ACCOUNT_ID, CF_KV_NAMESPACE
"""
import json, os, sys, time, zlib, datetime as dt
import numpy as np, requests

sys.path.insert(0, os.path.dirname(__file__))
from ecmwf import kv_put, kv_get_json, kv_delete, get, HOSTS, file_path  # noqa: E402

VERSION = 7   # V3.73: mesoanálise (helicidade, STP, SCP, LCL, lapse rate, jato de 850)
NORTH, SOUTH, WEST, EAST = 72.0, -60.0, -170.0, -15.0
TTL = 40 * 3600
CHUNK = 20 * 1024 * 1024
GFS_HOST = "https://noaa-gfs-bdp-pds.s3.amazonaws.com"
GEFS_HOST = "https://noaa-gefs-pds.s3.amazonaws.com"   # média do conjunto GEFS: a rodada das 00 UTC vai até 35 dias

# codificação de cada campo (o site lê isto do índice): lin -> v = lo + q*step ; sq -> v = (q/k)^2
ENC = {
    "t":     {"kind": "lin", "lo": -60.0, "step": 0.5},
    "td":    {"kind": "lin", "lo": -60.0, "step": 0.5},
    "u":     {"kind": "lin", "lo": -63.5, "step": 0.5},
    "v":     {"kind": "lin", "lo": -63.5, "step": 0.5},
    "gust":  {"kind": "lin", "lo": 0.0, "step": 1.0},
    "p":     {"kind": "lin", "lo": 880.0, "step": 0.75},
    "cape":  {"kind": "sq", "k": 3.0},
    "shear": {"kind": "lin", "lo": 0.0, "step": 0.25},
    "pr":    {"kind": "sq", "k": 25.0},
    "lt":    {"kind": "lin", "lo": 0.0, "step": 1.0},
    "sv":    {"kind": "lin", "lo": 0.0, "step": 1.0},
    "tmax":  {"kind": "lin", "lo": -60.0, "step": 0.5},
    "tmin":  {"kind": "lin", "lo": -60.0, "step": 0.5},
    "tcc":   {"kind": "lin", "lo": 0.0, "step": 1.0},
    "cl":    {"kind": "lin", "lo": 0.0, "step": 1.0},   # nuvens baixas (%)
    "cv":    {"kind": "lin", "lo": 0.0, "step": 1.0},   # nuvens "de verdade" (%): cirrus fino pesa pouco
    # V3.73: mesoanálise (só ECMWF 0,25°, até 144 h). Helicidade já com o sinal do hemisfério
    # corrigido: positivo = giro que favorece supercélula (no Sul o valor "cru" é negativo).
    "srh1":  {"kind": "lin", "lo": -200.0, "step": 4.0},   # m2/s2
    "srh3":  {"kind": "lin", "lo": -200.0, "step": 4.0},
    "shr1":  {"kind": "lin", "lo": 0.0, "step": 0.5},      # cisalhamento 0-1 km (nós)
    "stp":   {"kind": "lin", "lo": 0.0, "step": 0.05},     # Significant Tornado Parameter (camada fixa)
    "scp":   {"kind": "lin", "lo": 0.0, "step": 0.1},      # Supercell Composite Parameter
    "lcl":   {"kind": "lin", "lo": 0.0, "step": 16.0},     # altura da base da nuvem (m)
    "lr75":  {"kind": "lin", "lo": 3.0, "step": 0.03},     # gradiente térmico 700-500 hPa (°C/km)
    "jet":   {"kind": "lin", "lo": 0.0, "step": 0.5},      # vento em 850 hPa (nós): jato de baixos níveis
}
# série por ponto (Home): blocos de 20x20 pontos da grade 0,25° com todas as horas
TILE = 20
SERIES_VARS = ["t", "td", "tmax", "tmin", "pr", "tcc", "cv", "u", "v", "gust", "lt", "p", "cape"]
VARS = list(ENC)

def encode(name, a):
    e = ENC[name]
    a = np.asarray(a, dtype=np.float64)
    if e["kind"] == "lin":
        q = np.round((a - e["lo"]) / e["step"])
    else:
        q = np.round(np.sqrt(np.clip(a, 0, None)) * e["k"])
    q = np.where(np.isfinite(q), np.clip(q, 0, 254), 255)
    return q.astype(np.uint8)

def decode_q(name, q):
    """Igual ao que o site faz (usado nos testes)."""
    e = ENC[name]
    q = q.astype(np.float64)
    v = e["lo"] + q * e["step"] if e["kind"] == "lin" else (q / e["k"]) ** 2
    v[q == 255] = np.nan
    return v

# ---------------------------------------------------------------- nuvens
def _pct(a):
    if a is None:
        return None
    a = np.asarray(a, dtype=np.float64)
    return a * 100 if np.nanmax(np.where(np.isfinite(a), a, 0)) <= 1.01 else a

def cloud_fields(raw):
    """Nuvens baixas (cl) e nuvens "de verdade" (cv), 0-100 %.
    A cobertura total (tcc) conta um cirrus bem fininho lá em cima como 100 % nublado, e aí a
    previsão diz "nublado" com sol aparecendo. Aqui as nuvens baixas e médias contam inteiras e as
    altas contam pela espessura: com a água congelada da coluna (tciw, ECMWF) dá pra estimar a
    espessura óptica do cirrus (tau ~ 3*IWP/(2*rho_gelo*r_ef), r_ef ~30 um -> tau ~ 55*IWP em kg/m2).
    Sem tciw (GFS, HRRR) as altas contam 60 %. As camadas se juntam com sobreposição aleatória e o
    resultado nunca passa da cobertura total do próprio modelo."""
    low, mid, high, tot = (_pct(raw.get(k)) for k in ("lcc", "mcc", "hcc", "tcc"))
    if low is None or mid is None or high is None:
        return low, None
    low, mid, high = (np.clip(x, 0, 100) for x in (low, mid, high))
    ice = raw.get("tciw")
    if ice is not None:
        iwp = np.clip(np.nan_to_num(ice, nan=0.0), 0, None) / np.maximum(high / 100, 0.2)
        opac = 1 - np.exp(-55.0 * iwp)
    else:
        opac = 0.6
    cv = 100 * (1 - (1 - low / 100) * (1 - mid / 100) * (1 - high * opac / 100))
    if tot is not None:
        cv = np.where(np.isfinite(tot), np.minimum(cv, np.clip(tot, 0, 100)), cv)
    cv[~(np.isfinite(low) & np.isfinite(mid) & np.isfinite(high))] = np.nan
    return low, cv

# ---------------------------------------------------------------- índices derivados
def storm_fields(cape, cpr, shear, land):
    """Chance de tempestade com raios (lt) e potencial de tempestade severa (sv), 0–100.
    Igual à ideia do raio do próprio ECMWF (Lopez 2016): raio ~ chuva CONVECTIVA x raiz(CAPE).
    No mar dá bem menos raio que na terra. O severo também precisa de cisalhamento.
    É uma estimativa de modelo, não observação."""
    c = np.clip(np.nan_to_num(cape, nan=0.0), 0, None)
    q = np.clip(np.nan_to_num(cpr, nan=0.0), 0, None)
    s = np.nan_to_num(shear, nan=0.0)
    lf = 0.15 + 0.85 * np.clip(np.nan_to_num(land, nan=0.0), 0, 1)
    idx = q * np.sqrt(c) * lf
    lt = 100 * (1 - np.exp(-idx / 25))
    lt[c < 100] = 0
    sv = lt * np.clip((s - 10) / 15, 0, 1) ** 0.8 * np.clip((c - 800) / 1700, 0, 1) ** 0.6
    bad = ~np.isfinite(cape) | ~np.isfinite(cpr)
    lt[bad] = np.nan
    sv[bad | ~np.isfinite(shear)] = np.nan
    return lt, sv

def finish(raw, pr, cpr=None):
    """raw: campos já recortados nas unidades do modelo -> dicionário pronto para gravar."""
    t2, d2 = raw.get("2t"), raw.get("2d")
    u, v = raw.get("10u"), raw.get("10v")
    u5, v5 = raw.get("u500"), raw.get("v500")
    out = {
        "t": None if t2 is None else t2 - 273.15,
        "td": None if d2 is None else d2 - 273.15,
        "u": u, "v": v,
        "gust": None if raw.get("gust") is None else raw["gust"] * 3.6,
        "p": None if raw.get("msl") is None else raw["msl"] / 100,
        "cape": raw.get("cape"),
        "shear": None if any(x is None for x in (u, v, u5, v5)) else np.hypot(u5 - u, v5 - v),
        "pr": pr,
        "tmax": None if raw.get("tmax") is None else raw["tmax"] - 273.15,
        "tmin": None if raw.get("tmin") is None else raw["tmin"] - 273.15,
        "tcc": None if raw.get("tcc") is None else (raw["tcc"] * 100 if np.nanmax(raw["tcc"]) <= 1.01 else raw["tcc"]),
    }
    if out["td"] is not None and out["t"] is not None:
        out["td"] = np.minimum(out["td"], out["t"])
    out["cl"], out["cv"] = cloud_fields(raw)
    land = raw.get("lsm")
    if land is None:
        land = np.ones_like(pr) if pr is not None else None
    if out["cape"] is not None and cpr is not None and out["shear"] is not None:
        out["lt"], out["sv"] = storm_fields(out["cape"], cpr, out["shear"], land)
    else:
        out["lt"] = out["sv"] = None
    try:
        out.update(meso_fields(raw, out["cape"]))
    except Exception as e:
        print("   mesoanálise falhou:", e)
    return out

ML = (925, 850, 700, 500)

def meso_fields(raw, cape):
    """V3.73: parâmetros de tempestade severa (igual ao Skew-T do site, mas na grade inteira).
    Perfil: vento 10 m + 925/850/700/500 hPa. Movimento da tempestade por Bunkers (no Sul, o que
    desvia pra esquerda). Helicidade 0-1 e 0-3 km relativa à tempestade."""
    need = ["10u", "10v", "2t", "2d", "msl", "sp"] + [f"{k}{p}" for p in ML for k in ("u", "v", "gh")] + ["t700", "t500"]
    if any(raw.get(k) is None for k in need):
        return {}
    u10, v10, T2, D2 = raw["10u"], raw["10v"], raw["2t"], raw["2d"]
    ny, nx = u10.shape
    lat = (NORTH - (NORTH - SOUTH) * np.arange(ny) / max(1, ny - 1))[:, None] * np.ones((1, nx))
    sg = np.where(lat < 0, -1.0, 1.0)
    with np.errstate(all="ignore"):
        elev = np.clip(29.27 * T2 * np.log(raw["msl"] / raw["sp"]), -50, 6000)
        H, U, V = [np.full_like(u10, 10.0)], [u10], [v10]
        for p in ML:
            h = raw[f"gh{p}"] - elev
            h = np.where(h > 30, h, np.nan)          # nível embaixo do chão
            H.append(h); U.append(raw[f"u{p}"]); V.append(raw[f"v{p}"])

        def wind_at(ht):
            if ht <= 10:
                return u10, v10
            ru, rv = np.full_like(u10, np.nan), np.full_like(u10, np.nan)
            lh, lu, lv = H[0].copy(), U[0].copy(), V[0].copy()
            for k in range(1, len(H)):
                h, u, v = H[k], U[k], V[k]
                ok = np.isfinite(h)
                m = ok & np.isnan(ru) & (ht >= lh) & (ht <= h)
                f = (ht - lh) / np.where(h - lh == 0, 1, h - lh)
                ru = np.where(m, lu + f * (u - lu), ru); rv = np.where(m, lv + f * (v - lv), rv)
                lh = np.where(ok, h, lh); lu = np.where(ok, u, lu); lv = np.where(ok, v, lv)
            ru = np.where(np.isnan(ru), lu, ru); rv = np.where(np.isnan(rv), lv, rv)   # acima do topo: usa o último
            return ru, rv

        W = {h: wind_at(h) for h in sorted(set(list(range(0, 3001, 250)) + list(range(0, 6001, 500)) + [5500, 6000]))}
        mu = np.mean([W[h][0] for h in range(0, 6001, 500)], axis=0); mv = np.mean([W[h][1] for h in range(0, 6001, 500)], axis=0)
        lou = (W[0][0] + W[250][0] + W[500][0]) / 3; lov = (W[0][1] + W[250][1] + W[500][1]) / 3
        hiu = (W[5500][0] + W[6000][0]) / 2; hiv = (W[5500][1] + W[6000][1]) / 2
        su, sv = hiu - lou, hiv - lov; sm = np.hypot(su, sv); sm = np.where(sm < 1e-3, 1e-3, sm)
        D = 7.5 * sg
        cu, cv = mu + D * sv / sm, mv - D * su / sm

        def srh(top):
            s = np.zeros_like(u10)
            for h in range(0, top, 250):
                au, av = W[h]; bu, bv = W[h + 250]
                s += (bu - cu) * (av - cv) - (au - cu) * (bv - cv)
            return s * sg

        srh1, srh3 = srh(1000), srh(3000)
        shr1 = np.hypot(W[1000][0] - u10, W[1000][1] - v10)
        shr6 = np.hypot(W[6000][0] - u10, W[6000][1] - v10)
        lcl = np.clip(125.0 * (T2 - np.minimum(D2, T2)), 0, 4000)
        lr75 = (raw["t700"] - raw["t500"]) / ((raw["gh500"] - raw["gh700"]) / 1000.0)
        c = np.clip(np.nan_to_num(cape, nan=np.nan) if cape is not None else np.full_like(u10, np.nan), 0, None)
        stp = c / 1500 * np.clip((2000 - lcl) / 1000, 0, 1) * (srh1 / 150) * np.where(shr6 < 12.5, 0, np.minimum(1.5, shr6 / 20))
        scp = c / 1000 * (srh3 / 50) * np.where(shr6 < 10, 0, np.minimum(1, shr6 / 20))
        jet = np.hypot(raw["u850"], raw["v850"]) * 1.944
        jet = np.where(np.isfinite(H[2]), jet, np.nan)
    return {"srh1": srh1, "srh3": srh3, "shr1": shr1 * 1.944, "stp": np.clip(stp, 0, None), "scp": np.clip(scp, 0, None),
            "lcl": lcl, "lr75": np.where(np.isfinite(H[3]), lr75, np.nan), "jet": jet}

# ---------------------------------------------------------------- leitura GRIB2 (eccodes)
NAMES = {"2t": "2t", "2d": "2d", "10u": "10u", "10v": "10v", "msl": "msl", "prmsl": "msl",
         "tp": "tp", "prate": "prate", "mucape": "cape", "cape": "cape",
         "10fg": "gust", "fg10": "gust", "i10fg": "gust", "gust": "gust", "fg310": "gust", "10fg3": "gust", "10fg6": "gust", "fg3": "gust",
         "cp": "cp", "cprat": "cprat", "lsm": "lsm", "lsm_gfs": "lsm", "land": "lsm",
         "mx2t3": "tmax", "mx2t6": "tmax", "tmax": "tmax", "mn2t3": "tmin", "mn2t6": "tmin", "tmin": "tmin",
         "sp": "sp", "tcc": "tcc", "lcc": "lcc", "mcc": "mcc", "hcc": "hcc", "tciw": "tciw", "2r": "rh2"}

def crop_grib(blob, factor=1, tag="m"):
    """Lê o GRIB2 e devolve {nome: matriz norte->sul, oeste->leste} recortada nas Américas."""
    path = f"/tmp/wx-{tag}.grib2"
    with open(path, "wb") as f:
        f.write(blob)
    import eccodes as ec
    fields, shape = {}, None
    with open(path, "rb") as f:
        while True:
            gid = ec.codes_grib_new_from_file(f)
            if gid is None:
                break
            try:
                short = ec.codes_get(gid, "shortName")
                tol = ec.codes_get(gid, "typeOfLevel")
                lev = ec.codes_get(gid, "level")
                ni, nj = ec.codes_get(gid, "Ni"), ec.codes_get(gid, "Nj")
                la1 = ec.codes_get(gid, "latitudeOfFirstGridPointInDegrees")
                lo1 = ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees")
                di = ec.codes_get(gid, "iDirectionIncrementInDegrees")
                dj = ec.codes_get(gid, "jDirectionIncrementInDegrees")
                vals = ec.codes_get_values(gid).reshape(nj, ni)
                miss = ec.codes_get(gid, "missingValue")
            finally:
                ec.codes_release(gid)
            if tol == "isobaricInhPa":
                if int(lev) not in (925, 850, 700, 500) or short not in ("u", "v", "gh", "t"):
                    continue
                name = short + str(int(lev))
            else:
                name = NAMES.get(short)
                if name is None:
                    continue
                if name == "cape" and "cape" in fields and tol == "surface":
                    continue                      # GFS: prefere a CAPE 180-0 mb (parcela mais instável)
            lats = la1 - dj * np.arange(nj)
            if la1 < -80:                         # grade sul->norte
                lats = la1 + dj * np.arange(nj)
            lons = ((lo1 + di * np.arange(ni)) + 180) % 360 - 180
            rows = np.where((lats >= SOUTH - 1e-6) & (lats <= NORTH + 1e-6))[0]
            rows = rows[np.argsort(-lats[rows])]          # norte -> sul
            cols = np.where((lons >= WEST - 1e-6) & (lons <= EAST + 1e-6))[0]
            cols = cols[np.argsort(lons[cols])]           # oeste -> leste
            rows, cols = rows[::factor], cols[::factor]
            sub = vals[np.ix_(rows, cols)].astype(np.float64)
            sub[sub == miss] = np.nan
            fields[name] = sub
            shape = sub.shape
    return fields, shape

def ranges_of(parts):
    out = []
    for a, b in sorted(parts):
        if out and a <= out[-1][1] + 1:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out

def fetch_ranges(url, ranges):
    blob = bytearray()
    for a, b in ranges:
        r = get(url, headers={"Range": f"bytes={a}-{b}" if b is not None else f"bytes={a}-"})
        if r is None:
            return None
        blob += r.content
    return bytes(blob)

# ---------------------------------------------------------------- ECMWF
GUSTS = ("10fg", "fg310", "10fg3", "10fg6", "fg10", "i10fg", "fg3")
EC_SFC = {"2t", "2d", "10u", "10v", "msl", "sp", "tp", "cp", "lsm", "mucape", "cape", "mx2t3", "mn2t3", "tcc", "lcc", "mcc", "hcc", "tciw", *GUSTS}

def ec_index(host, run, step):
    r = get(f"{host}/{file_path(run, step)}.index")
    if r is None:
        return None
    out = []
    for line in r.text.splitlines():
        try:
            out.append(json.loads(line))
        except ValueError:
            pass
    return out

def ec_step(host, run, step, factor, seen):
    idx = ec_index(host, run, step)
    if not idx:
        return None
    if not seen:
        sfc = sorted({e.get("param") for e in idx if e.get("levtype") == "sfc"})
        print("  ECMWF parâmetros de superfície na rodada:", ",".join(sfc))
        seen.add(1)
    parts = []
    have_cape = any(e.get("param") == "mucape" for e in idx)
    sfc_here = {e.get("param") for e in idx if e.get("levtype") == "sfc"}
    gust_here = [g for g in GUSTS if g in sfc_here]
    if not gust_here and "nogust" not in seen:
        seen.add("nogust")
        print(f"  ECMWF hora {step}: sem rajada; parâmetros aqui:", ",".join(sorted(sfc_here)))
    skip_gust = set(gust_here[1:])          # usa só um nome de rajada por hora
    for e in idx:
        p, lt = e.get("param"), e.get("levtype")
        ok = (lt == "sfc" and p in EC_SFC and p not in skip_gust and not (p == "cape" and have_cape)) or \
             (lt == "pl" and p in ("u", "v") and str(e.get("levelist")) == "500") or \
             (factor == 1 and lt == "pl" and ((p in ("u", "v", "gh") and str(e.get("levelist")) in ("925", "850", "700", "500")) or
                                              (p == "t" and str(e.get("levelist")) in ("700", "500"))))
        if ok:
            parts.append((e["_offset"], e["_offset"] + e["_length"] - 1))
    if not parts:
        return None
    blob = fetch_ranges(f"{host}/{file_path(run, step)}.grib2", ranges_of(parts))
    if blob is None:
        return None
    return crop_grib(blob, factor, "ec")

def ec_latest():
    now = dt.datetime.now(dt.timezone.utc)
    base = now.replace(minute=0, second=0, microsecond=0, hour=now.hour - now.hour % 12)
    for back in range(0, 4):
        run = base - dt.timedelta(hours=12 * back)
        for host in HOSTS:
            if ec_index(host, run, 240):
                return run, host
        print("ECMWF", run.strftime("%Y-%m-%d %Hz"), "ainda sem a hora 240")
    raise SystemExit("Nenhuma rodada do ECMWF completa agora.")

# ---------------------------------------------------------------- GFS
GFS_WANT = {("TMP", "2 m above ground"), ("DPT", "2 m above ground"), ("UGRD", "10 m above ground"),
            ("VGRD", "10 m above ground"), ("GUST", "surface"), ("PRMSL", "mean sea level"),
            ("PRATE", "surface"), ("CPRAT", "surface"), ("LAND", "surface"), ("CAPE", "180-0 mb above ground"),
            ("TMAX", "2 m above ground"), ("TMIN", "2 m above ground"), ("TCDC", "entire atmosphere"),
            ("LCDC", "low cloud layer"), ("MCDC", "middle cloud layer"), ("HCDC", "high cloud layer"),
            ("UGRD", "500 mb"), ("VGRD", "500 mb")}

def gfs_url(run, fh):
    d, h = run.strftime("%Y%m%d"), run.hour
    return f"{GFS_HOST}/gfs.{d}/{h:02d}/atmos/gfs.t{h:02d}z.pgrb2.1p00.f{fh:03d}"

def gfs_latest():
    now = dt.datetime.now(dt.timezone.utc)
    base = now.replace(minute=0, second=0, microsecond=0, hour=now.hour - now.hour % 6)
    for back in range(0, 6):
        run = base - dt.timedelta(hours=6 * back)
        r = get(gfs_url(run, 384) + ".idx")
        if r is not None:
            return run
        print("GFS", run.strftime("%Y-%m-%d %Hz"), "ainda sem a hora 384")
    return None

def gfs_step(run, fh):
    r = get(gfs_url(run, fh) + ".idx")
    if r is None:
        return None
    lines = [l.split(":") for l in r.text.splitlines() if l.count(":") >= 5]
    parts = []
    for k, l in enumerate(lines):
        if (l[3], l[4]) in GFS_WANT:
            a = int(l[1])
            b = int(lines[k + 1][1]) - 1 if k + 1 < len(lines) else None
            parts.append((a, b))
    if not parts:
        return None
    rr = [[a, b] for a, b in parts]
    rr.sort(key=lambda x: x[0])
    merged = []
    for a, b in rr:
        if merged and merged[-1][1] is not None and a <= merged[-1][1] + 1:
            merged[-1][1] = b if b is None else max(merged[-1][1], b)
        else:
            merged.append([a, b])
    blob = fetch_ranges(gfs_url(run, fh), merged)
    if blob is None:
        return None
    return crop_grib(blob, 1, "gfs")

# ---------------------------------------------------------------- GEFS (tendência até 35 dias)
GEFS_WANT = {("TMP", "2 m above ground"), ("RH", "2 m above ground"), ("UGRD", "10 m above ground"),
             ("VGRD", "10 m above ground"), ("PRMSL", "mean sea level"), ("TMAX", "2 m above ground"),
             ("TMIN", "2 m above ground"), ("TCDC", "entire atmosphere"), ("CAPE", "180-0 mb above ground")}

def gefs_url(run, fh):
    return f"{GEFS_HOST}/gefs.{run:%Y%m%d}/00/atmos/pgrb2ap5/geavg.t00z.pgrb2a.0p50.f{fh:03d}"

def gefs_latest():
    """Rodada 00 UTC mais nova da média do GEFS que já chegou ao fim (hora 840 = 35 dias)."""
    today = dt.datetime.now(dt.timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    for back in range(0, 3):
        run = today - dt.timedelta(days=back)
        if get(gefs_url(run, 840) + ".idx") is not None:
            return run
        print("GEFS", run.strftime("%Y-%m-%d 00z"), "ainda sem a hora 840")
    return None

def gefs_step(run, fh):
    r = get(gefs_url(run, fh) + ".idx")
    if r is None:
        return None
    lines = [l.split(":") for l in r.text.splitlines() if l.count(":") >= 5]
    parts = []
    for k, l in enumerate(lines):
        apcp = l[3] == "APCP" and l[4] == "surface" and l[5].startswith(f"{fh - 6}-{fh} hour acc")
        if (l[3], l[4]) in GEFS_WANT or apcp:
            a = int(l[1])
            b = int(lines[k + 1][1]) - 1 if k + 1 < len(lines) else None
            parts.append((a, b))
    if not parts:
        return None
    merged = []
    for a, b in sorted(parts):
        if merged and merged[-1][1] is not None and a <= merged[-1][1] + 1:
            merged[-1][1] = b if b is None else max(merged[-1][1], b)
        else:
            merged.append([a, b])
    blob = fetch_ranges(gefs_url(run, fh), merged)
    if blob is None:
        return None
    raw, shape = crop_grib(blob, 2, "gefs")          # 0,5° -> 1°
    t, rh = raw.get("2t"), raw.get("rh2")
    if t is not None and rh is not None:              # ponto de orvalho pela fórmula de Magnus
        tc = t - 273.15
        g = np.log(np.clip(rh, 1, 100) / 100) + 17.62 * tc / (243.12 + tc)
        raw["2d"] = 243.12 * g / (17.62 - g) + 273.15
    return raw, shape

# ---------------------------------------------------------------- pacote
class Packer:
    def __init__(self, stamp):
        self.stamp, self.chunks, self.cur = stamp, [], bytearray()

    def add(self, arr):
        z = zlib.compress(np.ascontiguousarray(arr).tobytes(), 9)
        if len(self.cur) + len(z) > CHUNK and self.cur:
            self.chunks.append(bytes(self.cur)); self.cur = bytearray()
        off = len(self.cur)
        self.cur += z
        return [len(self.chunks), off, len(z)]

    def close(self):
        if self.cur:
            self.chunks.append(bytes(self.cur)); self.cur = bytearray()
        return self.chunks

SERIES = []   # por hora: (tier, {var: uint8 na grade daquele tier})

def add_step(packer, steps, tier, hour, valid_ms, fields, shape):
    blk, keep = {}, {}
    for name in VARS:
        a = fields.get(name)
        if a is None:
            continue
        if a.shape != shape:
            print("   ", name, "com tamanho diferente, pulei"); continue
        q = encode(name, a)
        blk[name] = packer.add(q)
        if name in SERIES_VARS:
            keep[name] = q
    steps.append({"t": valid_ms, "tier": tier, "h": hour, "b": blk})
    SERIES.append((tier, keep))

def build_tiles(packer, tiers):
    """Blocos de TILE x TILE pontos da grade 0,25° com TODAS as horas de cada variável da série.
    Horas de grade mais grossa (0,5° / 1°) usam o ponto mais perto."""
    g0 = tiers[0]
    ny, nx = g0["ny"], g0["nx"]
    maps = []
    for g in tiers:
        k = 0.25 / g["res"]
        ri = np.minimum(g["ny"] - 1, np.round(np.arange(ny) * k).astype(int))
        ci = np.minimum(g["nx"] - 1, np.round(np.arange(nx) * k).astype(int))
        maps.append((ri, ci))
    nst, nv = len(SERIES), len(SERIES_VARS)
    tny, tnx = -(-ny // TILE), -(-nx // TILE)
    out = []
    for ty in range(tny):
        r0, r1 = ty * TILE, min(ny, ty * TILE + TILE)
        for tx in range(tnx):
            c0, c1 = tx * TILE, min(nx, tx * TILE + TILE)
            cube = np.full((nst, nv, TILE, TILE), 255, dtype=np.uint8)
            for si, (tier, keep) in enumerate(SERIES):
                ri, ci = maps[tier]
                rr, cc = ri[r0:r1], ci[c0:c1]
                for vi, v in enumerate(SERIES_VARS):
                    a = keep.get(v)
                    if a is not None:
                        cube[si, vi, :r1 - r0, :c1 - c0] = a[np.ix_(rr, cc)]
            out.append(packer.add(cube))
    return {"size": TILE, "ny": tny, "nx": tnx, "vars": SERIES_VARS, "b": out}

def grid_meta(res, shape, model, label):
    ny, nx = shape
    return {"model": model, "label": label, "res": res, "north": NORTH, "west": WEST, "ny": ny, "nx": nx}

# ---------------------------------------------------------------- principal
def main():
    run, host = ec_latest()
    stamp = run.strftime("%Y%m%d%H")
    old = kv_get_json("wx2-index.json")
    if old and old.get("stamp") == stamp and old.get("version") == VERSION and not os.environ.get("FORCE"):
        print("Rodada", stamp, "já está no KV. Nada a fazer."); return
    print("ECMWF", stamp, "de", host)
    packer, steps, tiers, seen = Packer(stamp), [], [], set()
    plan = [(0, list(range(0, 145, 3)), 1, 0.25, "ECMWF IFS 0,25°"),
            (1, list(range(150, 241, 6)), 2, 0.5, "ECMWF IFS 0,5°")]
    last_valid, tp_prev, cp_prev, h_prev = None, None, None, None
    for tier, hours, factor, res, label in plan:
        for h in hours:
            t0 = time.time()
            got = ec_step(host, run, h, factor, seen)
            if got is None and host != HOSTS[-1]:
                got = ec_step(HOSTS[-1], run, h, factor, seen)
            if got is None:
                print("  ECMWF hora", h, "faltou"); tp_prev = cp_prev = None; continue
            raw, shape = got
            if len(tiers) == tier:
                tiers.append(grid_meta(res, shape, "ECMWF", label))
            # chuva: o tp é acumulado desde o início (m); precisa da hora anterior NA MESMA grade
            def rate(name, prev):
                a = raw.get(name)
                if a is not None and prev is not None and prev.shape != a.shape:
                    prev = prev[::2, ::2] if prev[::2, ::2].shape == a.shape else None
                if a is not None and prev is not None and h_prev is not None and h > h_prev:
                    return np.clip((a - prev) * 1000 / (h - h_prev), 0, None)
                if a is not None and h == 0:
                    return np.zeros_like(a)
                return None
            pr, cpr = rate("tp", tp_prev), rate("cp", cp_prev)
            tp_prev, cp_prev, h_prev = raw.get("tp"), raw.get("cp"), h
            valid = int((run + dt.timedelta(hours=h)).timestamp() * 1000)
            shp = (tiers[tier]["ny"], tiers[tier]["nx"])
            add_step(packer, steps, tier, h, valid, finish(raw, pr, cpr), shp)
            last_valid = valid
            print(f"  ECMWF {h:3d} h · {time.time()-t0:.0f}s")
    if len([s for s in steps if s["tier"] == 0]) < 30:
        raise SystemExit("Faltaram horas demais do ECMWF; tenta de novo depois.")
    # GFS para depois do fim do ECMWF, só nas horas 00 e 12 UTC
    grun = gfs_latest()
    if grun is not None and last_valid is not None:
        print("GFS", grun.strftime("%Y%m%d%H"))
        for fh in range(3, 385, 3):
            vt = grun + dt.timedelta(hours=fh)
            valid = int(vt.timestamp() * 1000)
            if valid <= last_valid or vt.hour % 12:
                continue
            got = gfs_step(grun, fh)
            if got is None:
                print("  GFS hora", fh, "faltou"); continue
            raw, shape = got
            if len(tiers) == 2:
                tiers.append(grid_meta(1.0, shape, "GFS", "NOAA GFS 1°"))
            pr = None if raw.get("prate") is None else np.clip(raw["prate"] * 3600, 0, None)
            cpr = None if raw.get("cprat") is None else np.clip(raw["cprat"] * 3600, 0, None)
            add_step(packer, steps, 2, fh, valid, finish(raw, pr, cpr), shape)
            last_valid = max(last_valid, valid)
            print(f"  GFS {fh:3d} h")
    # GEFS (média dos 31 membros) depois do GFS, de 6 em 6 h, até 35 dias. É só tendência.
    erun = gefs_latest() if last_valid is not None else None
    if erun is not None:
        print("GEFS", erun.strftime("%Y%m%d 00z"))
        for fh in range(6, 841, 6):
            vt = erun + dt.timedelta(hours=fh)
            valid = int(vt.timestamp() * 1000)
            if valid <= last_valid:
                continue
            got = gefs_step(erun, fh)
            if got is None:
                print("  GEFS hora", fh, "faltou"); continue
            raw, shape = got
            if len(tiers) == 3:
                tiers.append(grid_meta(1.0, shape, "GEFS", "NOAA GEFS média 1°"))
            if len(tiers) < 4:
                print("  GEFS sem a grade do GFS antes; pulei"); break
            pr = None if raw.get("tp") is None else np.clip(raw["tp"] / 6, 0, None)
            add_step(packer, steps, 3, fh, valid, finish(raw, pr), shape)
        print("  GEFS até", (erun + dt.timedelta(hours=840)).strftime("%d/%m"), "·", sum(1 for s in steps if s["tier"] == 3), "horas")
    t0 = time.time()
    tiles = build_tiles(packer, tiers)
    print(f"  série por ponto: {tiles['ny']}x{tiles['nx']} blocos em {time.time()-t0:.0f}s")
    chunks = packer.close()
    keys = []
    for k, c in enumerate(chunks):
        key = f"wx2-{stamp}-{k}.bin"
        kv_put(key, c, "application/octet-stream", TTL)
        keys.append(key)
        print("  pacote", key, f"{len(c)/1e6:.1f} MB")
    index = {"version": VERSION, "stamp": stamp, "run": int(run.timestamp() * 1000), "made": int(time.time() * 1000),
             "gfsRun": int(grun.timestamp() * 1000) if grun else None,
             "gefsRun": int(erun.timestamp() * 1000) if erun else None, "keys": keys, "tiers": tiers,
             "enc": ENC, "vars": VARS, "steps": steps, "tiles": tiles,
             "source": "ECMWF IFS (dados abertos, CC BY 4.0) · NOAA GFS e GEFS (domínio público)"}
    kv_put("wx2-index.json", json.dumps(index, separators=(",", ":")), "application/json")
    if old and old.get("stamp") != stamp:
        for k in old.get("keys", []):
            kv_delete(k)
    print("Pronto:", len(steps), "horas,", len(keys), "pacotes,", sum(map(len, chunks)) / 1e6, "MB")

if __name__ == "__main__":
    main()
