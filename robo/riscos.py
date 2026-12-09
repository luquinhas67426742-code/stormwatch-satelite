"""Inflow Risks — outlook automático de tempestade severa (Dia 1, 2 e 3), no estilo dos outlooks
do SPC / rawinsonde.com, mas feito pelo Inflow.

Como funciona:
  * Lê do Cloudflare KV a última rodada do mapa do tempo (ECMWF 0,25°, com a mesoanálise: CAPE,
    cisalhamento 0-6 km, helicidade 0-1/0-3 km, STP, SCP, LCL, gradiente 700-500, jato de 850 e a
    chance de raio "lt" de cada 3 h) e o WRF do SMN (4 km, América do Sul) quando tiver.
  * Para cada 3 h: chance de ter tempestade ali (lt) x quanto o ambiente favorece cada perigo.
    Os limiares seguem o que os estudos com relatos REAIS de granizo/vento/tornado mostram
    (Taszarek et al. 2020/2021, Brooks 2003, SPC): WMAXSHEAR = raiz(2*CAPE) x cisalhamento 0-6 km
    acima de ~500 m2/s2 separa tempestade comum de severa; STP >= 1 é o ambiente típico dos tornados
    significativos; gradiente forte (>7 °C/km) ajuda o granizo grande.
  * Junta as horas do dia (12Z -> 12Z, igual SPC) e espalha ~40 km em volta (a probabilidade é
    "dentro de 40 km de um ponto").
  * Converte em categorias TSTM / MRGL / SLGT / ENH / MDT / HIGH com as regras do SPC.

É uma estimativa automática de modelo: não é aviso oficial.
Grava 1 valor no KV por rodada ("risks.json"), então gasta ~8 gravações por dia.
"""
import base64, json, os, sys, time, zlib, datetime as dt
import numpy as np, requests
from scipy import ndimage

sys.path.insert(0, os.path.dirname(__file__))
from ecmwf import kv_put, kv_get_json, kv_url, kv_headers  # noqa: E402
from wx_americas import decode_q  # noqa: E402

VERSION = 1
NEED = ["lt", "cape", "shear", "srh1", "stp", "lcl", "lr75", "jet", "gust", "pr"]
CACHE = {}

def kv_bytes(key):
    if key in CACHE:
        return CACHE[key]
    for k in range(3):
        r = requests.get(kv_url(key), headers=kv_headers(), timeout=300)
        if r.ok:
            CACHE[key] = r.content
            return r.content
        print("  KV leitura", key, r.status_code); time.sleep(3)
    r.raise_for_status()

def field(index, step, name, shape):
    b = step["b"].get(name)
    if not b:
        return None
    ci, off, ln = b
    raw = kv_bytes(index["keys"][ci])[off:off + ln]
    q = np.frombuffer(zlib.decompress(raw), dtype=np.uint8).reshape(shape)
    return decode_q(name, q)

def day_windows(now):
    start = now.replace(minute=0, second=0, microsecond=0, hour=12)
    if now.hour < 12:
        start -= dt.timedelta(days=1)
    return [(start + dt.timedelta(days=d), start + dt.timedelta(days=d + 1)) for d in range(3)]

def hazards(f):
    """Chance de cada perigo SE tiver tempestade naquele ponto (0-1), e os ambientes 'significativos'."""
    c = np.clip(np.nan_to_num(f["cape"]), 0, None)
    s = np.nan_to_num(f["shear"])                        # m/s, 0-6 km
    wms = np.sqrt(2 * c) * s                             # WMAXSHEAR (m2/s2)
    lr = np.nan_to_num(f["lr75"], nan=6.0)
    jet = np.nan_to_num(f["jet"])                        # nós
    gust = np.nan_to_num(f["gust"])                      # km/h
    srh1 = np.nan_to_num(f["srh1"])
    lcl = np.nan_to_num(f["lcl"], nan=2000.0)
    stp = np.nan_to_num(f["stp"])
    # V1.1: escala ajustada comparando com o outlook do rawinsonde.com (Taszarek, calibrado com relatos)
    hail = np.clip((wms - 500) / 1800, 0, 1) * (0.28 + 0.14 * np.clip((lr - 6.5) / 1.5, 0, 1))
    hail *= np.clip((c - 300) / 700, 0, 1)
    wind = (np.clip((wms - 400) / 1800, 0, 1) * 0.30
            + 0.12 * np.clip((jet - 30) / 30, 0, 1) * np.clip(c / 1000, 0, 1)
            + 0.10 * np.clip((gust - 70) / 50, 0, 1))
    wind = np.clip(wind, 0, 0.6)
    tor = (0.16 * np.clip(stp / 4, 0, 1)
           + 0.05 * np.clip((srh1 - 100) / 200, 0, 1) * np.clip((1500 - lcl) / 1000, 0, 1) * np.clip(c / 1000, 0, 1))
    tor = np.clip(tor, 0, 0.3)
    sig_h = (wms > 1500) & (lr > 7.0) & (c > 2000)
    sig_w = (wms > 1800) | ((jet > 50) & (c > 1000))
    sig_t = (stp > 3) & (srh1 > 200) & (lcl < 1000)
    return hail, wind, tor, sig_h, sig_w, sig_t

def spread(p, cells):
    """'Dentro de 40 km': pega o máximo em volta e suaviza."""
    if cells < 1:
        return p
    r = int(np.ceil(cells))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    fp = (yy ** 2 + xx ** 2) <= cells ** 2
    m = ndimage.maximum_filter(p, footprint=fp, mode="nearest")
    return ndimage.gaussian_filter(m, sigma=max(0.6, cells * 0.6), mode="nearest")

def category(T, H, W, Tor, sh, sw, st):
    cat = np.zeros(T.shape, np.uint8)
    cat[T >= 0.15] = 1
    cat[(H >= 0.05) | (W >= 0.05) | (Tor >= 0.02)] = 2
    cat[(H >= 0.15) | (W >= 0.15) | (Tor >= 0.05)] = 3
    cat[(H >= 0.30) | (W >= 0.30) | (Tor >= 0.10) | (sh & (H >= 0.15)) | (sw & (W >= 0.15))] = 4
    cat[(W >= 0.45) | (Tor >= 0.15) | (st & (Tor >= 0.10)) | (sh & (H >= 0.45))] = 5
    cat[(Tor >= 0.30) | (st & (Tor >= 0.15)) | (sw & (W >= 0.60))] = 6
    return cat

def wrf_signal(windows):
    """Chance de tempestade de cada dia pelo WRF do SMN (4 km), levada pra grade de 0,25°."""
    idx = kv_get_json("wrf-sam-index.json")
    if not idx or "pr" not in idx.get("vars", []):
        print("   WRF índice:", None if not idx else (idx.get("stamp"), idx.get("vars")))
        return None
    g = idx["tiers"][0]
    shape = (g["ny"], g["nx"])
    out = []
    for a, b in windows:
        a_ms, b_ms = a.timestamp() * 1000, b.timestamp() * 1000
        steps = [s for s in idx["steps"] if a_ms < s["t"] <= b_ms]
        print(f"   WRF {a:%d/%m}: {len(steps)} horas")
        if len(steps) < 6:
            out.append(None); continue
        keep = np.ones(shape)
        for s in steps:
            pr = field(idx, s, "pr", shape)
            if pr is None:
                continue
            c = field(idx, s, "cape", shape) if "cape" in s["b"] else None
            # sem CAPE no WRF: chuva forte (>= ~4 mm/h) já indica convecção; o CAPE do ECMWF entra depois no "T"
            cf = np.clip(np.nan_to_num(c) / 800, 0, 1) if c is not None else 1.0
            p = np.clip((np.nan_to_num(pr) - 1) / 6, 0, 1) * cf * 0.5
            keep *= 1 - p
        out.append(1 - keep)
    return {"grid": g, "days": out, "run": idx.get("run")}

def to_grid(wsig, g_ec, shape_ec):
    """Leva a grade fina do WRF para os pontos da grade do ECMWF (máximo em volta de cada ponto)."""
    gw = wsig["grid"]
    ny, nx = shape_ec
    lat = g_ec["north"] - np.arange(ny) * g_ec["res"]
    lon = g_ec["west"] + np.arange(nx) * g_ec["res"]
    ri = np.round((gw["north"] - lat) / gw["res"]).astype(int)
    ci = np.round((lon - gw["west"]) / gw["res"]).astype(int)
    okr = (ri >= 0) & (ri < gw["ny"]); okc = (ci >= 0) & (ci < gw["nx"])
    res = []
    k = max(1, int(round(g_ec["res"] / gw["res"])))
    for d in wsig["days"]:
        if d is None:
            res.append(None); continue
        dm = ndimage.maximum_filter(d, size=k, mode="nearest")
        o = np.full(shape_ec, np.nan)
        rr, cc = np.where(okr)[0], np.where(okc)[0]
        o[np.ix_(rr, cc)] = dm[np.ix_(ri[rr], ci[cc])]
        res.append(o)
    return res

def pack(a):
    return base64.b64encode(zlib.compress(np.ascontiguousarray(a, dtype=np.uint8).tobytes(), 9)).decode()

def main():
    idx = kv_get_json("wx2-index.json")
    if not idx:
        raise SystemExit("Sem o mapa do tempo no KV.")
    g = idx["tiers"][0]
    shape = (g["ny"], g["nx"])
    now = dt.datetime.now(dt.timezone.utc)
    windows = day_windows(now)
    print("ECMWF", idx["stamp"], "· dias:", [w[0].strftime("%d/%m %HZ") for w in windows])
    try:
        wsig = wrf_signal(windows)
        wday = to_grid(wsig, g, shape) if wsig else [None] * 3
        print("WRF SMN:", "sim" if wsig else "não", [d is not None for d in wday])
    except Exception as e:
        print("WRF falhou:", e); wsig, wday = None, [None] * 3
    cells = 40 / (111 * g["res"])          # 40 km em pontos de grade
    days = []
    for di, (a, b) in enumerate(windows):
        a_ms, b_ms = a.timestamp() * 1000, b.timestamp() * 1000
        steps = [s for s in idx["steps"] if s["tier"] == 0 and a_ms < s["t"] <= b_ms and all(v in s["b"] for v in NEED)]
        if len(steps) < 4:
            print("  dia", di + 1, "sem horas suficientes do ECMWF"); days.append(None); continue
        kT, kH, kW, kTor = (np.ones(shape) for _ in range(4))
        mT, mH, mW, mTor = (np.zeros(shape) for _ in range(4))
        SH = np.zeros(shape, bool); SW = np.zeros(shape, bool); ST = np.zeros(shape, bool)
        for s in steps:
            f = {v: field(idx, s, v, shape) for v in NEED}
            lt = np.clip(np.nan_to_num(f["lt"]) / 100, 0, 1)
            h, w, t, sh, sw, st = hazards(f)
            pT, pH, pW, pTo = 0.6 * lt, lt * h, lt * w, lt * t
            kT *= 1 - pT; kH *= 1 - pH; kW *= 1 - pW; kTor *= 1 - pTo
            mT = np.maximum(mT, pT); mH = np.maximum(mH, pH); mW = np.maximum(mW, pW); mTor = np.maximum(mTor, pTo)
            SH |= sh & (lt > 0.3); SW |= sw & (lt > 0.3); ST |= st & (lt > 0.3)
        # as horas de um mesmo dia não são independentes (a mesma tempestade dura horas):
        # parte do pico do dia e só soma um pouco das outras horas
        comb = lambda k, m: m + 0.35 * ((1 - k) - m)
        T, H, W, TO = comb(kT, mT), comb(kH, mH), comb(kW, mW), comb(kTor, mTor)
        wd = wday[di]
        if wd is not None:
            # onde o WRF (4 km) vê tempestade, reforça; onde não vê, segura um pouco
            ok = np.isfinite(wd)
            wdz = np.where(ok, wd, 0)
            ratio = np.where(ok, np.clip((0.5 * T + 0.5 * wdz + 0.02) / (T + 0.02), 0.6, 1.5), 1.0)
            T = np.where(ok, 0.5 * T + 0.5 * np.maximum(T, wdz), T)
            H, W, TO = np.clip(H * ratio, 0, 0.9), np.clip(W * ratio, 0, 0.9), np.clip(TO * ratio, 0, 0.6)
        T, H, W, TO = (np.clip(spread(x, cells), 0, 1) for x in (T, H, W, TO))
        SH = spread(SH.astype(float), cells) > 0.3
        SW = spread(SW.astype(float), cells) > 0.3
        ST = spread(ST.astype(float), cells) > 0.3
        SH &= H >= 0.15; SW &= W >= 0.15; ST &= TO >= 0.10
        cat = category(T, H, W, TO, SH, SW, ST)
        sig = (SH * 1 + SW * 2 + ST * 4).astype(np.uint8)
        pct = lambda x: np.round(np.clip(x, 0, 1) * 100).astype(np.uint8)
        counts = {n: int((cat >= k).sum()) for k, n in enumerate(["", "TSTM", "MRGL", "SLGT", "ENH", "MDT", "HIGH"]) if k}
        print(f"  dia {di+1} {a:%d/%m} · {len(steps)} horas ECMWF · WRF {'sim' if wd is not None else 'não'} · pontos {counts}"
              f" · máx granizo {H.max():.2f} vento {W.max():.2f} tornado {TO.max():.2f}")
        for nm, X in (("granizo", H), ("vento", W), ("tornado", TO), ("raio", T)):
            k = int(np.argmax(X)); yy, xx = divmod(k, shape[1])
            print(f"      {nm} máx em {g['north']-yy*g['res']:.1f},{g['west']+xx*g['res']:.1f}")
        for kc, nm in ((3, "SLGT"), (4, "ENH"), (5, "MDT")):
            ys, xs = np.where(cat >= kc)
            if len(ys):
                print(f"      {nm}: lat {g['north']-ys.max()*g['res']:.0f}..{g['north']-ys.min()*g['res']:.0f} lon {g['west']+xs.min()*g['res']:.0f}..{g['west']+xs.max()*g['res']:.0f}")
        days.append({"start": int(a_ms), "end": int(b_ms), "wrf": wd is not None, "hours": len(steps),
                     "cat": pack(cat), "t": pack(pct(T)), "hail": pack(pct(H)), "wind": pack(pct(W)), "tor": pack(pct(TO)), "sig": pack(sig)})
    out = {"version": VERSION, "made": int(time.time() * 1000), "run": idx.get("run"), "stamp": idx.get("stamp"),
           "wrfRun": wsig.get("run") if wsig else None,
           "grid": {"north": g["north"], "west": g["west"], "res": g["res"], "ny": g["ny"], "nx": g["nx"]},
           "days": days, "source": "Inflow Risks · ECMWF IFS (CC BY 4.0) + WRF SMN Argentina (CC BY 2.5 AR)"}
    body = json.dumps(out, separators=(",", ":"))
    kv_put("risks.json", body, "application/json", 3 * 24 * 3600)
    print("Pronto:", f"{len(body)/1e3:.0f} kB")

if __name__ == "__main__":
    main()
