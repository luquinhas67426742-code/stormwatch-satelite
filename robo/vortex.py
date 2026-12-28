"""
Prev Vortex · mapa de chuva mais provável (América do Sul, próximas 48 h, de 3 em 3 h)
--------------------------------------------------------------------------------------
Junta modelos públicos numa grade de 0,1 grau:
  smn   · WRF do SMN Argentina, 4 km        cpt  · WRF do CPTEC/INPE, 7 km
  ecmwf · IFS do ECMWF, 0,1 ou 0,25 grau    icon · ICON do DWD, 13 km
  gfs   · GFS da NOAA, 0,25 grau            aifs · IA do ECMWF, 0,25 grau
Para cada ponto e janela de 3 h:
  chance    = média (com pesos) da fração de vizinhos até ~30 km com chuva >= 1 mm em cada modelo
  chuva     = padrão da média com pesos, com as intensidades reais dos modelos devolvidas
              (probability-matched mean), para a média não virar uma garoa em todo lugar
  confiança = quanto os modelos concordam (com menos de 3 modelos nunca é alta)
Os pesos ainda são iniciais (mais resolução = mais peso). Não foram calibrados com observação.

Uso: python robo/vortex.py <pasta de saída>
"""
import datetime as dt, io, json, os, sys, time, traceback
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from PIL import Image
from scipy.ndimage import distance_transform_edt, gaussian_filter, map_coordinates, uniform_filter
from scipy.spatial import cKDTree

sys.path.insert(0, os.path.dirname(__file__))
from wrf_regional import CPT_FIELDS, cpt_latest, cpt_url, get, read_grib, smn_latest, smn_url  # noqa: E402
from ecmwf import HOSTS  # noqa: E402

N, S_, W, E, RES = 13.0, -57.0, -83.0, -33.0, 0.1
LAT = N - RES * np.arange(int(round((N - S_) / RES)) + 1)
LON = W + RES * np.arange(int(round((E - W) / RES)) + 1)
NY, NX = len(LAT), len(LON)
PASSO, JANELAS = 3, 16
PESO = {"smn": 1.0, "cpt": 0.75, "ecmwf": 0.9, "icon": 0.7, "aifs": 0.5, "gfs": 0.45}
NOME = {"smn": "WRF SMN 4 km", "cpt": "WRF CPTEC 7 km", "ecmwf": "ECMWF 10 km", "icon": "ICON 13 km", "aifs": "AIFS (IA) 25 km", "gfs": "GFS 25 km"}
UTC = dt.timezone.utc
AGORA = dt.datetime.now(UTC)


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


# Cada modelo devolve (rodada, função acumulado(hora de previsão) -> mm desde o começo da rodada, na nossa grade)
def m_gfs():
    url = lambda r, f: f"https://noaa-gfs-bdp-pds.s3.amazonaws.com/gfs.{r:%Y%m%d}/{r:%H}/atmos/gfs.t{r:%H}z.pgrb2.0p25.f{f:03d}"
    base = AGORA.replace(minute=0, second=0, microsecond=0, hour=AGORA.hour // 6 * 6)
    run = next((r for r in (base - dt.timedelta(hours=6 * k) for k in range(6)) if get(url(r, 72) + ".idx", tries=1)), None)
    if run is None:
        return None

    def acc(f):
        if f == 0:
            return np.zeros((NY, NX))
        L = [l.split(":") for l in get(url(run, f) + ".idx").text.splitlines()]
        def total(t):                                  # "0-27 hour acc fcst" ou "0-2 day acc fcst"
            return t.startswith("0-") and "acc" in t
        k = [i for i, l in enumerate(L) if l[3] == "APCP" and total(l[5])][-1]
        r = get(url(run, f), headers={"Range": f"bytes={L[k][1]}-{int(L[k+1][1]) - 1}"})
        return regular(*grib_regular(r.content))
    return run, acc


def m_ecmwf():
    def url(h, r, f, g):
        return f"{h}/{r:%Y%m%d}/{r:%H}z/ifs/{g}/{'oper' if r.hour % 12 == 0 else 'scda'}/{r:%Y%m%d%H}0000-{f}h-{'oper' if r.hour % 12 == 0 else 'scda'}-fc{'-sfc' if g == '0p1' else ''}"
    base = AGORA.replace(minute=0, second=0, microsecond=0, hour=AGORA.hour // 6 * 6)
    for k in range(6):
        r = base - dt.timedelta(hours=6 * k)
        for g in ("0p1", "0p25"):
            for h in HOSTS:
                ult = int((AGORA - r).total_seconds() // 3600) + 51
                ult -= ult % 3
                if get(url(h, r, ult, g) + ".index", tries=1):
                    print("  ECMWF grade", g)

                    def acc(f):
                        if f == 0:
                            return np.zeros((NY, NX))
                        e = next(j for j in map(json.loads, get(url(h, r, f, g) + ".index").text.splitlines()) if j["param"] == "tp")
                        q = get(url(h, r, f, g) + ".grib2", headers={"Range": f"bytes={e['_offset']}-{e['_offset'] + e['_length'] - 1}"})
                        return regular(*grib_regular(q.content)) * 1000
                    return r, acc
    return None


def m_aifs():
    """Previsão por IA do ECMWF: sai de 6 em 6 h; as janelas de 3 h dividem o total ao meio."""
    url = lambda h, r, f: f"{h}/{r:%Y%m%d}/{r:%H}z/aifs-single/0p25/oper/{r:%Y%m%d%H}0000-{f}h-oper-fc"
    base = AGORA.replace(minute=0, second=0, microsecond=0, hour=AGORA.hour // 6 * 6)
    r, h = next(((r, h) for r in (base - dt.timedelta(hours=6 * k) for k in range(6)) for h in HOSTS if get(url(h, r, 78) + ".index", tries=1)), (None, None))
    if r is None:
        return None
    memo = {0: np.zeros((NY, NX))}

    def acc(f):
        if f % 6:
            return (acc(f - 3) + acc(f + 3)) / 2
        if f not in memo:
            e = next(j for j in map(json.loads, get(url(h, r, f) + ".index").text.splitlines()) if j["param"] == "tp")
            q = get(url(h, r, f) + ".grib2", headers={"Range": f"bytes={e['_offset']}-{e['_offset'] + e['_length'] - 1}"})
            memo[f] = regular(*grib_regular(q.content))
            if e.get("levtype") and np.nanmax(memo[f]) < 3:      # veio em metros
                memo[f] = memo[f] * 1000
        return memo[f]
    return r, acc


def m_icon():
    B = "https://opendata.dwd.de/weather/nwp/v1/m/icon/p"
    url = lambda r, f, v="TOT_PREC": f"{B}/{v}/r/{r:%Y-%m-%dT%H}%3A00/s/PT{f:03d}H00M.grib2"
    base = AGORA.replace(minute=0, second=0, microsecond=0, hour=AGORA.hour // 6 * 6)
    run = next((r for r in (base - dt.timedelta(hours=6 * k) for k in range(5)) if get(url(r, 72), tries=1)), None)
    if run is None:
        return None
    import eccodes as ec

    def cru(u):
        gid = ec.codes_new_from_message(get(u).content)
        try:
            return ec.codes_get_values(gid)
        finally:
            ec.codes_release(gid)
    la, lo = (cru(url(run, 0, v)) for v in ("CLAT", "CLON"))
    if np.abs(la).max() < 2:
        la, lo = np.degrees(la), np.degrees(lo)
    P = Pontos(la, lo, 0.3)
    return run, lambda f: np.zeros((NY, NX)) if f == 0 else P(cru(url(run, f)))


def m_cpt():
    run = cpt_latest()
    if run is None:
        return None
    P = []

    def acc(f):
        if f == 0:
            return np.zeros((NY, NX))
        L = [l.split(":") for l in get(cpt_url(run, f, "inv")).text.splitlines() if l.count(":") >= 6]
        k = next(i for i, l in enumerate(L) if CPT_FIELDS.get((l[3], l[4])) == "acc")
        b = int(L[k + 1][1]) - 1 if k + 1 < len(L) else ""
        r = get(cpt_url(run, f), headers={"Range": f"bytes={L[k][1]}-{b}"})
        c, la, lo, _ = read_grib(r.content, lambda *a: "acc", f"vx{f}")
        if not P:
            P.append(Pontos(la, lo, 0.15))
        return P[0](c["acc"])
    acc(3)
    return run, acc


def m_smn():
    import h5py
    run = smn_latest()
    if run is None:
        return None
    P, memo = [], {}

    def cru(f):
        h = h5py.File(io.BytesIO(get(smn_url(run, f)).content), "r")
        a = np.asarray(h["PP"][...], float); a = a[0] if a.ndim == 3 else a
        a[np.abs(a) > 1e19] = np.nan
        if not P:
            P.append(Pontos(h["lat"][...], h["lon"][...], 0.1))
        return a
    # O PP é acumulado desde o começo ou só da última hora? Os dados respondem.
    a, b = cru(23), cru(24)
    cai = float(np.nanmean(b < a - 0.1))
    total = cai < 0.001
    print(f"  SMN: PP {'acumulado desde o começo' if total else 'da última hora'} (cai em {cai*100:.2f}% dos pontos)")
    if total:
        return run, lambda f: P[0](cru(f))

    def acc(f):
        if f == 0:
            return np.zeros((NY, NX))
        if f not in memo:
            with ThreadPoolExecutor(3) as ex:
                memo[f] = acc(f - 3) + sum(P[0](x) for x in ex.map(cru, (f - 2, f - 1, f)))
        return memo[f]
    return run, acc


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


def grava_png(caminho, chuva, chance, conf):
    """R = chuva (raiz x 20), G = chance em %, B = confiança (1 baixa, 2 média, 3 alta). Linhas em Mercator."""
    my = lambda la: np.log(np.tan(np.pi / 4 + np.radians(la) / 2))
    alt = 860
    la = np.degrees(2 * np.arctan(np.exp(np.linspace(my(N), my(S_), alt))) - np.pi / 2)
    i = np.clip(np.round((N - la) / RES).astype(int), 0, NY - 1)
    r = np.clip(np.round(np.sqrt(chuva) * 10) * 2, 0, 254); g = np.round(chance * 20) * 5
    Image.fromarray(np.dstack([r, g, conf]).astype(np.uint8)[i]).save(caminho, optimize=True)


def main(pasta):
    os.makedirs(pasta, exist_ok=True)
    ini = AGORA.replace(minute=0, second=0, microsecond=0, hour=AGORA.hour // PASSO * PASSO)
    tempos = [ini + dt.timedelta(hours=PASSO * k) for k in range(JANELAS + 1)]
    dados, info = {}, {}
    for m, fn in (("gfs", m_gfs), ("ecmwf", m_ecmwf), ("aifs", m_aifs), ("icon", m_icon), ("cpt", m_cpt), ("smn", m_smn)):
        t0 = time.time()
        try:
            r = fn()
            if r is None:
                raise RuntimeError("sem rodada")
            run, acc = r
            hs = [int((t - run).total_seconds() // 3600) for t in tempos]
            if hs[0] < 0 or (AGORA - run).total_seconds() > 42 * 3600:
                raise RuntimeError("rodada velha")
            campos, ant = [], None
            for h in hs:
                try:
                    a = acc(h)
                except Exception as e:
                    print(f"   {m} hora {h}: {type(e).__name__}"); a = None
                campos.append(None if a is None or ant is None else np.clip(a - ant, 0, 400)); ant = a
            campos = campos[1:]
            n = sum(c is not None for c in campos)
            if n < JANELAS // 2:
                raise RuntimeError("poucas horas")
            dados[m] = campos
            info[m] = {"nome": NOME[m], "rodada": run.strftime("%Y-%m-%dT%H:00Z"), "janelas": n, "peso": PESO[m]}
            md = [round(float(np.nanmean(c)), 2) for c in campos if c is not None]
            mx = max(float(np.nanmax(c)) for c in campos if c is not None)
            print(f"{m}: rodada {run:%d/%m %Hz}, {n} janelas, média {md}, máx {mx:.0f} mm/3h, {time.time()-t0:.0f}s")
        except Exception as e:
            print(f"{m}: FORA ({e})"); traceback.print_exc(limit=2)
    if len(dados) < 3:
        sys.exit("Menos de 3 modelos responderam: mantendo o mapa anterior.")
    lista = []
    for k in range(JANELAS):
        A = {m: c[k] for m, c in dados.items() if c[k] is not None}
        if len(A) < 3:
            print("janela", k, "com poucos modelos"); continue
        P = {m: PESO[m] * borda(np.isfinite(a)) for m, a in A.items()}
        tot = sum(P.values()); P = {m: p / tot for m, p in P.items()}
        media = sum(P[m] * np.nan_to_num(A[m]) for m in A)
        chance = np.clip(sum(P[m] * uniform_filter((np.nan_to_num(A[m]) >= 1).astype(float), 7) for m in A), 0, 1)
        chuva = devolve_intensidade(gaussian_filter(media, 0.6), list(A.values()), list(P.values()))
        chuva[(chance < 0.3) | (chuva < 0.2)] = 0
        ac = np.maximum(chance, 1 - chance)
        conf = np.where(ac >= 0.8, 3, np.where(ac >= 0.62, 2, 1))
        qt = sum((np.isfinite(a)).astype(int) for a in A.values())
        conf = np.where(qt < 3, np.minimum(conf, 2), conf)
        nome = f"chuva-{len(lista):02d}.png"
        grava_png(os.path.join(pasta, nome), chuva, chance, conf)
        lista.append({"de": tempos[k].strftime("%Y-%m-%dT%H:00Z"), "ate": tempos[k + 1].strftime("%Y-%m-%dT%H:00Z"), "png": nome, "modelos": list(A)})
        print(f"janela {k}: chuva média {chuva.mean():.2f}, máx {chuva.max():.0f}, chance>50% em {(chance>.5).mean()*100:.0f}%, {len(A)} modelos")
    if len(lista) < JANELAS // 2:
        sys.exit("Poucas janelas prontas.")
    json.dump({"versao": 1, "gerado": AGORA.strftime("%Y-%m-%dT%H:%MZ"), "caixa": [N, S_, W, E], "modelos": info, "janelas": lista},
              open(os.path.join(pasta, "vortex.json"), "w"), ensure_ascii=False)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "saida")
