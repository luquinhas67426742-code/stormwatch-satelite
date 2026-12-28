"""
Prev Vortex · previsão mais provável (América do Sul, até 15 dias)
------------------------------------------------------------------
Junta modelos públicos numa grade de 0,1 grau:
  smn   · WRF do SMN Argentina, 4 km (até 72 h)     cpt  · WRF do CPTEC/INPE, 7 km (até 120 h)
  ecmwf · IFS do ECMWF, 0,1 grau (15 dias)          icon · ICON do DWD, 13 km (até 180 h)
  aifs  · IA do ECMWF, 0,25 grau (15 dias)          gfs  · GFS da NOAA, 0,25 grau (15 dias)
Horários: de 3 em 3 h até 3 dias, de 6 em 6 h até 10 dias, de 12 em 12 h até o fim.
Campos: chuva, chance e confiança; temperatura, umidade e nuvens (total, baixas, médias, altas); vento, rajada e direção; pressão e CAPE.
Chuva = probability-matched mean; o resto = média com pesos (mais resolução = mais peso).
Os pesos ainda são iniciais. Não foram calibrados com observação.

Cada modelo roda num processo separado e grava os campos em /tmp; depois a mistura junta tudo.
Uso: python robo/vortex.py <pasta de saída>
"""
import datetime as dt, io, json, multiprocessing as mp, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, uniform_filter
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from wrf_regional import CPT_FIELDS, cpt_latest, cpt_url, get, read_grib, smn_latest, smn_url  # noqa: E402
from ecmwf import HOSTS  # noqa: E402
from wx_americas import cloud_fields  # noqa: E402

N, S_, W, E, RES = 13.0, -57.0, -83.0, -33.0, 0.1
LAT = N - RES * np.arange(int(round((N - S_) / RES)) + 1)
LON = W + RES * np.arange(int(round((E - W) / RES)) + 1)
NY, NX, ALT = len(LAT), len(LON), 861
PESO = {"smn": 1.0, "cpt": 0.75, "ecmwf": 0.9, "icon": 0.7, "aifs": 0.5, "gfs": 0.45}
NOME = {"smn": "WRF SMN 4 km", "cpt": "WRF CPTEC 7 km", "ecmwf": "ECMWF 10 km", "icon": "ICON 13 km", "aifs": "AIFS (IA) 25 km", "gfs": "GFS 25 km"}
CAMPOS = ("chuva", "t", "ur", "nuv", "nb", "nm", "na", "u", "v", "raj", "p", "cape")   # p = pressão - 1000
UTC = dt.timezone.utc
AGORA = dt.datetime.fromisoformat(os.environ["VORTEX_AGORA"]) if os.environ.get("VORTEX_AGORA") else dt.datetime.now(UTC)
os.environ["VORTEX_AGORA"] = AGORA.isoformat()
TMP = os.environ.get("VORTEX_TMP", "/tmp/vortex")


def horarios():
    """Limites das janelas: 3 h até ~72 h, 6 h até ~240 h, 12 h até 15 dias da rodada mais velha aceitável."""
    t = [AGORA.replace(minute=0, second=0, microsecond=0, hour=AGORA.hour // 3 * 3)]
    h = lambda: (t[-1] - t[0]).total_seconds() / 3600
    while h() < 72 or t[-1].hour % 6:
        t.append(t[-1] + dt.timedelta(hours=3))
    while h() < 240 or t[-1].hour % 12:
        t.append(t[-1] + dt.timedelta(hours=6))
    while h() < 348:
        t.append(t[-1] + dt.timedelta(hours=12))
    return t


def baixa_msgs(url, faixas):
    """Baixa vários pedaços do mesmo arquivo ao mesmo tempo. faixas = {campo: (início, fim)}"""
    def um(i):
        r = get(url, headers={"Range": f"bytes={i[1][0]}-{i[1][1]}"})
        return i[0], None if r is None else r.content
    with ThreadPoolExecutor(5) as ex:
        return {k: v for k, v in ex.map(um, faixas.items()) if v}


def nuvens(o):
    """nuv = céu coberto "de verdade" (cirrus fininho pesa pouco); nb, nm, na = baixas, médias e altas."""
    c = {k: o.pop(k) for k in ("tcc", "lcc", "mcc", "hcc", "tciw") if k in o}
    nb, nuv = cloud_fields(c)
    if nuv is None:
        return
    pc = lambda a: np.clip(a * 100 if np.nanmax(a) <= 1.01 else a, 0, 100)
    o["nuv"], o["nb"], o["nm"], o["na"] = nuv, nb, pc(c["mcc"]), pc(c["hcc"])


def ur_de(t, td):
    e = lambda x: np.exp(17.62 * x / (243.12 + x))
    return np.clip(100 * e(td) / e(t), 0, 100)


def regular(vals, la, lo):
    """Grade lat/lon regular -> nossa grade (bilinear)."""
    if la[0] < la[-1]:
        la, vals = la[::-1], vals[::-1]
    o = np.argsort(lo); lo, vals = lo[o], vals[:, o]
    yy = (la[0] - LAT) / (la[0] - la[1]); xx = (LON - lo[0]) / (lo[1] - lo[0])
    Y, X = np.meshgrid(yy, xx, indexing="ij")
    return map_coordinates(vals, [Y, X], order=1, mode="nearest")


class Pontos:
    """Pontos soltos -> nossa grade. Média dos pontos dentro da célula; onde não cai nenhum, o vizinho mais perto."""
    def __init__(self, la, lo, alcance):
        la = np.asarray(la, float).ravel(); lo = (np.asarray(lo, float).ravel() + 180) % 360 - 180
        i = np.round((N - la) / RES).astype(int); j = np.round((lo - W) / RES).astype(int)
        self.k = np.where((i >= 0) & (i < NY) & (j >= 0) & (j < NX))[0]
        self.c = i[self.k] * NX + j[self.k]
        self.n = np.bincount(self.c, minlength=NY * NX)
        perto = np.where((la > S_ - 1) & (la < N + 1) & (lo > W - 1) & (lo < E + 1))[0]
        Y, X = np.meshgrid(LAT, LON, indexing="ij"); f = np.cos(np.radians(Y))
        # distância aproximada em graus
        arv = cKDTree(np.c_[la[perto], lo[perto] * np.cos(np.radians(la[perto]))])
        d, q = arv.query(np.c_[Y.ravel(), (X * f).ravel()], workers=-1)
        self.v = perto[q]; self.fora = d > alcance

    def __call__(self, a):
        a = np.asarray(a, float).ravel()
        s = np.bincount(self.c, weights=np.nan_to_num(a[self.k]), minlength=NY * NX)
        out = np.where(self.n > 0, s / np.maximum(self.n, 1), a[self.v])
        out[self.fora] = np.nan
        return out.reshape(NY, NX)


def grib_regular(blob):
    import eccodes as ec
    gid = ec.codes_new_from_message(bytes(blob))
    try:
        ni, nj = ec.codes_get(gid, "Ni"), ec.codes_get(gid, "Nj")
        v = ec.codes_get_values(gid).reshape(nj, ni)
        la = np.linspace(ec.codes_get(gid, "latitudeOfFirstGridPointInDegrees"), ec.codes_get(gid, "latitudeOfLastGridPointInDegrees"), nj)
        lo = ec.codes_get(gid, "longitudeOfFirstGridPointInDegrees") + ec.codes_get(gid, "iDirectionIncrementInDegrees") * np.arange(ni)
        return v, la, (lo + 180) % 360 - 180
    finally:
        ec.codes_release(gid)



rodada6 = lambda k: AGORA.replace(minute=0, second=0, microsecond=0, hour=AGORA.hour // 6 * 6) - dt.timedelta(hours=6 * k)


# Cada modelo devolve (rodada, última hora, função campos(hora) -> {campo: matriz}, com "acc" = chuva desde o começo)
def m_gfs():
    url = lambda r, f: f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{r:%Y%m%d}/{r:%H}/atmos/gfs.t{r:%H}z.pgrb2.0p25.f{f:03d}"
    run = next((r for r in map(rodada6, range(6)) if get(url(r, 384) + ".idx", tries=1)), None)
    if run is None:
        return None
    Q = {("TMP", "2 m above ground"): "t", ("RH", "2 m above ground"): "ur", ("UGRD", "10 m above ground"): "u", ("VGRD", "10 m above ground"): "v",
         ("GUST", "surface"): "raj", ("PRMSL", "mean sea level"): "p", ("TCDC", "entire atmosphere"): "tcc", ("LCDC", "low cloud layer"): "lcc", ("MCDC", "middle cloud layer"): "mcc", ("HCDC", "high cloud layer"): "hcc", ("CAPE", "surface"): "cape"}

    def campos(f):
        L = [l.split(":") for l in get(url(run, f) + ".idx").text.splitlines()]
        fx = {}
        for i, l in enumerate(L):
            n = Q.get((l[3], l[4]))
            if l[3] == "APCP" and l[5].startswith("0-"):
                n = "acc"
            if n and (n not in fx or n == "acc") and i + 1 < len(L):
                fx[n] = (l[1], int(L[i + 1][1]) - 1)
        o = {k: regular(*grib_regular(b)) for k, b in baixa_msgs(url(run, f), fx).items()}
        o["t"] = o["t"] - 273.15; o["p"] = o["p"] / 100 - 1000
        for k in ("u", "v", "raj"):
            o[k] = o[k] * 3.6
        return o
    return run, 384, campos


def ecmwf_like(url, run, ult, grade):
    ALIAS = {"2t": "t", "2d": "td", "10u": "u", "10v": "v", "msl": "p", "tcc": "tcc", "lcc": "lcc", "mcc": "mcc", "hcc": "hcc", "tciw": "tciw", "mucape": "cape", "cape": "cape", "tp": "acc",
             "10fg": "raj", "10fg3": "raj", "10fg6": "raj", "max_10fg3": "raj", "max_10fg6": "raj", "i10fg": "raj"}
    visto = []

    def campos(f):
        g = grade(f); u = url(run, f, g)
        idx = [json.loads(l) for l in get(u + ".index").text.splitlines() if l.strip()]
        fx = {}
        for e in idx:
            n = ALIAS.get(e["param"])
            if n and e.get("levtype", "sfc") == "sfc" and n not in fx:
                fx[n] = (e["_offset"], e["_offset"] + e["_length"] - 1)
        if not visto:
            visto.append(1); print("  parâmetros:", ",".join(sorted({e["param"] for e in idx if e.get("levtype", "sfc") == "sfc"})), flush=True)
        o = {k: regular(*grib_regular(b)) for k, b in baixa_msgs(u + ".grib2", fx).items()}
        o["t"] = o["t"] - 273.15
        if "td" in o:
            o["ur"] = ur_de(o["t"], o.pop("td") - 273.15)
        o["p"] = o["p"] / 100 - 1000
        for k in ("u", "v", "raj"):
            if k in o:
                o[k] = o[k] * 3.6
        return o
    return run, ult, campos


def m_ecmwf():
    url = lambda h: lambda r, f, g: f"{h}/{r:%Y%m%d}/{r:%H}z/ifs/{g}/oper/{r:%Y%m%d%H}0000-{f}h-oper-fc{'-sfc' if g == '0p1' else ''}"
    for r in (rodada6(k) for k in range(7)):
        for h in HOSTS:
            if r.hour % 12 == 0 and get(url(h)(r, 360, "0p25") + ".index", tries=1):
                fino = get(url(h)(r, 90, "0p1") + ".index", tries=1) is not None
                m = url(h)
                run, ult, c = ecmwf_like(m, r, 360, lambda f: "0p1" if fino and f <= 90 else "0p25")

                def campos(f):
                    o = c(f)
                    if "acc" in o:
                        o["acc"] = o["acc"] * 1000
                    return o
                return run, ult, campos
    return None


def m_aifs():
    """IA do ECMWF: sai de 6 em 6 h; no meio, usa a média dos vizinhos."""
    url = lambda h: lambda r, f, g: f"{h}/{r:%Y%m%d}/{r:%H}z/aifs-single/0p25/oper/{r:%Y%m%d%H}0000-{f}h-oper-fc"
    for r in (rodada6(k) for k in range(6)):
        for h in HOSTS:
            if get(url(h)(r, 360, "") + ".index", tries=1):
                run, ult, c = ecmwf_like(url(h), r, 360, lambda f: "")
                memo = {}

                def campos(f):
                    if f % 6:
                        a, b = campos(f - 3), campos(f + 3)
                        return {k: (a[k] + b[k]) / 2 for k in a if k in b} | ({"acc": b["acc"] / 2} if "acc" in b and "acc" not in a else {})
                    if f not in memo:
                        for k in [k for k in memo if k < f - 6]:
                            del memo[k]
                        memo[f] = c(f)
                    return dict(memo[f])
                return run, ult, campos
    return None


def m_icon():
    import eccodes as ec
    B = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p"
    url = lambda r, f, v: f"{B}/{v}/r/{r:%Y-%m-%dT%H}%3A00/s/PT{f:03d}H00M.grib2"
    run = next((r for r in map(rodada6, range(6)) if r.hour % 12 == 0 and get(url(r, 180, "TOT_PREC"), tries=1)), None)
    if run is None:
        return None

    def le(b):
        gid = ec.codes_new_from_message(b)
        try:
            return ec.codes_get_values(gid)
        finally:
            ec.codes_release(gid)
    la, lo = (le(get(url(run, 0, v)).content) for v in ("CLAT", "CLON"))
    if np.abs(la).max() < 2:
        la, lo = np.degrees(la), np.degrees(lo)
    P = Pontos(la, lo, 0.3)
    V = {"TOT_PREC": "acc", "T_2M": "t", "TD_2M": "td", "U_10M": "u", "V_10M": "v", "VMAX_10M": "raj", "PMSL": "p", "CLCT": "tcc", "CLCL": "lcc", "CLCM": "mcc", "CLCH": "hcc", "CAPE_ML": "cape"}

    def campos(f):
        def um(v):
            r = get(url(run, f, v), tries=2)
            return V[v], None if r is None else r.content
        with ThreadPoolExecutor(5) as ex:
            o = {k: P(le(b)) for k, b in ex.map(um, V) if b}
        if "t" in o:
            o["t"] = o["t"] - 273.15
        if "td" in o:
            td = o.pop("td") - 273.15
            if "t" in o:
                o["ur"] = ur_de(o["t"], td)
        if "p" in o:
            o["p"] = o["p"] / 100 - 1000
        for k in ("u", "v", "raj"):
            if k in o:
                o[k] = o[k] * 3.6
        return o
    return run, 180, campos


def m_cpt():
    run = cpt_latest()
    if run is None:
        return None
    P = []
    Q = {"acc": "acc", "t": "t", "td": "td", "u": "u", "v": "v", "gust": "raj", "p": "p", "tcc": "tcc", "lcc": "lcc", "mcc": "mcc", "hcc": "hcc", "cape": "cape"}

    def campos(f):
        L = [l.split(":") for l in get(cpt_url(run, f, "inv")).text.splitlines() if l.count(":") >= 6]
        fx = {}
        for i, l in enumerate(L):
            n = Q.get(CPT_FIELDS.get((l[3], l[4])))
            if n and n not in fx:
                fx[n] = (int(l[1]), int(L[i + 1][1]) - 1 if i + 1 < len(L) else int(l[1]) + 30_000_000)
        o = {}
        for k, b in baixa_msgs(cpt_url(run, f), fx).items():
            c, la, lo, _ = read_grib(b, lambda *a: "x", f"vx{os.getpid()}")
            if not P:
                P.append(Pontos(la, lo, 0.15))
            o[k] = P[0](c["x"])
        if "t" in o:
            o["t"] = o["t"] - 273.15
        if "td" in o:
            o["ur"] = ur_de(o["t"], o.pop("td") - 273.15)
        if "p" in o:
            o["p"] = o["p"] / 100 - 1000
        for k in ("u", "v", "raj"):
            if k in o:
                o[k] = o[k] * 3.6
        return o
    campos(3)
    return run, 120, campos


def m_smn():
    import h5py
    run = smn_latest()
    if run is None:
        return None
    P, memo = [], {}

    def abre(f, nomes):
        h = h5py.File(io.BytesIO(get(smn_url(run, f)).content), "r")
        if not P:
            P.append(Pontos(h["lat"][...], h["lon"][...], 0.1))
        o = {}
        for n in nomes:
            if n in h:
                a = np.asarray(h[n][...], float); a = a[0] if a.ndim == 3 else a
                a[np.abs(a) > 1e19] = np.nan
                o[n] = a
        return o
    # O PP vem por hora (o valor cai de uma hora para outra), então é preciso somar.
    a, b = abre(23, ["PP"])["PP"], abre(24, ["PP"])["PP"]
    total = float(np.nanmean(b < a - 0.1)) < 0.001
    print("  SMN: PP", "acumulado desde o começo" if total else "por hora", flush=True)

    def acc(f, pp=None):
        if f <= 0:
            return np.zeros((NY, NX))
        if total:
            return P[0](pp if pp is not None else abre(f, ["PP"])["PP"])
        if f not in memo:
            with ThreadPoolExecutor(3) as ex:
                L = list(ex.map(lambda x: abre(x, ["PP"])["PP"], (f - 2, f - 1) if pp is not None else (f - 2, f - 1, f)))
            memo[f] = acc(f - 3) + sum(P[0](x) for x in L + ([pp] if pp is not None else []))
        return memo[f]

    def campos(f):
        o = abre(f, ["PP", "T2", "HR2", "magViento10", "dirViento10"])
        r = {"acc": acc(f, o.get("PP"))}
        if "T2" in o:
            r["t"] = P[0](o["T2"])
        if "HR2" in o:
            r["ur"] = P[0](o["HR2"])
        if "magViento10" in o and "dirViento10" in o:
            d = np.radians(o["dirViento10"]); m = o["magViento10"] * 3.6
            r["u"], r["v"] = P[0](-m * np.sin(d)), P[0](-m * np.cos(d))
        return r
    return run, 72, campos


MODELOS = {"gfs": m_gfs, "ecmwf": m_ecmwf, "aifs": m_aifs, "icon": m_icon, "cpt": m_cpt, "smn": m_smn}


def trabalha(m):
    """Processo de um modelo: grava /tmp/vortex/<m>-<janela>.npz"""
    t0 = time.time()
    try:
        r = MODELOS[m]()
        if r is None:
            raise RuntimeError("sem rodada")
        run, ult, campos = r
        T = horarios()
        if (AGORA - run).total_seconds() > 42 * 3600:
            raise RuntimeError("rodada velha")
        h0 = int((T[0] - run).total_seconds() // 3600)
        ant = campos(h0).get("acc") if h0 > 0 else np.zeros((NY, NX))
        n, chuva, falta = 0, [], set()
        for k in range(len(T) - 1):
            h = int((T[k + 1] - run).total_seconds() // 3600)
            if h > ult:
                break
            try:
                o = campos(h)
            except Exception as e:
                print(f"   {m} hora {h}: {type(e).__name__} {e}", flush=True); ant = None; continue
            nuvens(o)
            acc = o.pop("acc", None)
            if acc is not None and ant is not None:
                o["chuva"] = np.clip(acc - ant, 0, 600); chuva.append(round(float(np.nanmean(o["chuva"])), 2))
            ant = acc
            falta |= set(CAMPOS) - set(o)
            np.savez(f"{TMP}/{m}-{k:03d}.npz", **{c: o[c].astype(np.float16) for c in CAMPOS if c in o})
            n += 1
        json.dump({"nome": NOME[m], "rodada": run.strftime("%Y-%m-%dT%H:00Z"), "janelas": n, "peso": PESO[m]}, open(f"{TMP}/{m}.json", "w"))
        print(f"{m}: rodada {run:%d/%m %Hz}, {n} janelas, não tem {sorted(falta) or 'nada faltando'}, chuva média {chuva[:6]}, {time.time() - t0:.0f}s", flush=True)
    except Exception as e:
        print(f"{m}: FORA ({type(e).__name__} {e})", flush=True); traceback.print_exc(limit=3)


def borda(ok, larg=12):
    """Peso que some suavemente perto do limite do modelo, para não aparecer degrau no mapa."""
    if ok.all():
        return np.ones(ok.shape)
    return np.clip(distance_transform_edt(ok) / larg, 0, 1)


def devolve_intensidade(media, membros, pesos, lado=120):
    """Probability-matched mean em blocos com sobreposição."""
    soma = np.zeros(media.shape); w = np.zeros(media.shape); p = lado // 2
    j = np.hanning(lado + 2)[1:-1]; J = np.outer(j, j) + 1e-6
    for y in range(-p, NY, p):
        for x in range(-p, NX, p):
            s = np.s_[max(y, 0):min(y + lado, NY), max(x, 0):min(x + lado, NX)]
            m = media[s]
            if m.size == 0:
                continue
            jj = J[s[0].start - y:s[0].stop - y, s[1].start - x:s[1].stop - x]
            if m.max() < 0.05:
                w[s] += jj; continue
            v = np.concatenate([np.nan_to_num(a[s]).ravel() for a in membros])
            q = np.concatenate([(k[s]).ravel() for k in pesos])
            o = np.argsort(v); v, q = v[o], q[o]; c = np.cumsum(q); c /= c[-1]
            r = np.empty(m.size); r[np.argsort(m.ravel(), kind="stable")] = (np.arange(m.size) + 0.5) / m.size
            soma[s] += np.interp(r, c, v).reshape(m.shape) * jj; w[s] += jj
    return soma / np.maximum(w, 1e-9)



FAIXA = {"t": (-45, 55), "ur": (0, 100), "nuv": (0, 100), "nb": (0, 100), "nm": (0, 100), "na": (0, 100), "u": (-250, 250), "v": (-250, 250), "raj": (0, 300), "p": (-90, 80), "cape": (0, 9000)}


def mistura(k):
    """Junta os modelos da janela k. Devolve os 5 quadros de 3 canais, ou None."""
    A = {}
    for m in MODELOS:
        c = f"{TMP}/{m}-{k:03d}.npz"
        if os.path.exists(c):
            z = np.load(c); A[m] = {n: z[n].astype(np.float64) for n in z.files}
    T = horarios(); lead = (T[k] - T[0]).total_seconds() / 3600
    com = [m for m in A if "chuva" in A[m]]
    if len(com) < 2:
        return None
    P = {m: PESO[m] * borda(np.isfinite(A[m]["chuva"])) for m in com}
    tot = np.maximum(sum(P.values()), 1e-9); P = {m: p / tot for m, p in P.items()}
    C = {m: np.nan_to_num(A[m]["chuva"]) for m in com}
    chance = np.clip(sum(P[m] * uniform_filter((C[m] >= 1).astype(float), 7) for m in com), 0, 1)
    chuva = devolve_intensidade(gaussian_filter(sum(P[m] * C[m] for m in com), 0.6), list(C.values()), list(P.values()))
    chuva[(chance < 0.3) | (chuva < 0.2)] = 0
    ac = np.maximum(chance, 1 - chance)
    conf = np.where(ac >= 0.8, 3, np.where(ac >= 0.62, 2, 1))
    if len(com) < 3 or lead >= 120:        # poucos modelos ou mais de 5 dias: no máximo média
        conf = np.minimum(conf, 2)
    if lead >= 216:                        # mais de 9 dias: só tendência
        conf = np.minimum(conf, 1)
    F = {}
    for c in CAMPOS[1:]:
        s, w = np.zeros((NY, NX)), np.zeros((NY, NX))
        for m in A:
            if c in A[m]:
                a = A[m][c]; ok = np.isfinite(a) & (a >= FAIXA[c][0] - 1) & (a <= FAIXA[c][1] + 1)
                q = PESO[m] * borda(ok); s += q * np.where(ok, a, 0); w += q
        F[c] = np.where(w > 0, s / np.maximum(w, 1e-9), 0)
    # intensidade do vento: média das intensidades (a média de vetores sozinha enfraquece o vento)
    s, w = np.zeros((NY, NX)), np.zeros((NY, NX))
    for m in A:
        if "u" in A[m] and "v" in A[m]:
            v = np.hypot(A[m]["u"], A[m]["v"]); ok = np.isfinite(v)
            q = PESO[m] * borda(ok); s += q * np.nan_to_num(v); w += q
    vento = s / np.maximum(w, 1e-9)
    direc = (np.degrees(np.arctan2(-F["u"], -F["v"])) + 360) % 360           # de onde vem
    raj = np.maximum(F["raj"], vento)
    p = np.clip(np.round((gaussian_filter(F["p"], 1) + 100) * 10), 0, 65535).astype(int)   # (hPa - 900) x 10
    u8 = lambda a: np.clip(np.round(a), 0, 255)
    return {
        "a": (np.round(np.sqrt(chuva) * 10) * 2, np.round(chance * 20) * 5, conf),        # mm = (R/20)²
        "b": ((F["t"] + 50) * 2, np.round(F["ur"] / 2) * 2, np.round(F["nuv"] / 5) * 5),
        "c": (vento, raj, np.round(direc / 6) * 4),                                       # graus = B x 1,5
        "e": tuple(np.round(F[c] / 5) * 5 for c in ("nb", "nm", "na")),                   # nuvens baixas, médias, altas
        "d": (p >> 8, p & 255, np.round(np.sqrt(np.clip(F["cape"], 0, None)) * 2)),       # CAPE = (B/2)²
    }, com, u8


def main(pasta):
    os.makedirs(pasta, exist_ok=True); os.makedirs(TMP, exist_ok=True)
    for f in os.listdir(TMP):
        os.remove(f"{TMP}/{f}")
    ps = [mp.Process(target=trabalha, args=(m,)) for m in MODELOS]
    for p in ps:
        p.start()
    fim = time.time() + 40 * 60
    for p in ps:
        p.join(max(1, fim - time.time()))
        if p.is_alive():
            print("processo demorou demais, seguindo sem ele"); p.kill()
    info = {m: json.load(open(f"{TMP}/{m}.json")) for m in MODELOS if os.path.exists(f"{TMP}/{m}.json")}
    if len(info) < 3:
        sys.exit("Menos de 3 modelos responderam: mantendo o mapa anterior.")
    T = horarios()
    my = lambda la: np.log(np.tan(np.pi / 4 + np.radians(la) / 2))
    la = np.degrees(2 * np.arctan(np.exp(np.linspace(my(N), my(S_), ALT))) - np.pi / 2)
    linha = np.clip(np.round((N - la) / RES).astype(int), 0, NY - 1)
    with mp.Pool(4) as pool:
        quadros = pool.map(quadro, range(len(T) - 1), chunksize=1)
    ult = next((i for i, q in enumerate(quadros) if q is None), len(quadros))
    if ult < 16:
        sys.exit("Poucas janelas prontas.")
    # Folhas de 8 quadros (4 x 2): dias 1 a 3 na grade cheia, o resto na metade
    cheio = sum((t - T[0]).total_seconds() <= 72 * 3600 for t in T[1:ult + 1]); cheio -= cheio % 8
    folhas, k = [], 0
    while k < ult:
        passo = 1 if k < cheio else 2
        n = min(8 if passo == 1 else 16, ult - k)
        col = 4; h, w = (ALT + passo - 1) // passo, (NX + passo - 1) // passo
        for g in "abcde":
            im = np.zeros((h * -(-n // col), w * col, 3), np.uint8)
            for i in range(n):
                q = quadros[k + i][0][g][linha][::passo, ::passo]
                y, x = i // col * h, i % col * w
                im[y:y + h, x:x + w] = q
            Image.fromarray(im).save(f"{pasta}/{g}{len(folhas)}.webp", lossless=True, quality=60, method=4)
        folhas.append({"ini": k, "n": n, "w": w, "h": h, "col": col}); k += n
    Z = lambda t: t.strftime("%Y-%m-%dT%H:00Z")
    json.dump({"versao": 3, "gerado": AGORA.strftime("%Y-%m-%dT%H:%MZ"), "caixa": [N, S_, W, E], "modelos": info, "folhas": folhas,
               "janelas": [{"de": Z(T[i]), "ate": Z(T[i + 1]), "modelos": quadros[i][1]} for i in range(ult)]},
              open(f"{pasta}/vortex.json", "w"), ensure_ascii=False)
    print(ult, "janelas até", Z(T[ult]), "folhas", len(folhas), "tamanho", sum(os.path.getsize(f"{pasta}/{f}") for f in os.listdir(pasta)) // 1024, "KB")


def quadro(k):
    r = mistura(k)
    if r is None:
        return None
    G, com, u8 = r
    if k % 8 == 0:
        a, b, c, d = (G[g] for g in "abcd")
        print(f"janela {k}: {len(com)} modelos, chuva máx {(a[0].max()/20)**2:.0f}, T {b[0].min()/2-50:.0f}..{b[0].max()/2-50:.0f}, UR méd {b[1].mean():.0f}, nuv méd {b[2].mean():.0f}, vento máx {c[0].max():.0f}, raj máx {c[1].max():.0f}, p {((d[0]*256+d[1])/10+900).min():.0f}..{((d[0]*256+d[1])/10+900).max():.0f}, CAPE máx {(d[2].max()/2)**2:.0f}", flush=True)
    return {g: np.dstack([u8(x) for x in v]).astype(np.uint8) for g, v in G.items()}, com


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "saida")
