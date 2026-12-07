"""
Inflow · CÉLULAS DE TEMPESTADE (adaptação pro Brasil dos "triângulos" de alerta dos EUA)
------------------------------------------------------------------------------------------
Nos EUA o radar Doppler dá TVS/mesociclone/granizo e o NWS desenha polígonos de alerta.
No Brasil não tem esse dado aberto, então o Inflow estima pelo SATÉLITE (GOES-19, banda 13)
+ RAIOS (GLM):
  * célula = área de topo frio (< -52 °C)
  * "topo emergente" (overshooting top) = ponto bem mais frio que a bigorna em volta
  * "salto de raios" = raios dos últimos 10 min >= 2x a média dos 20 min antes
  * granizo provável = topo emergente + topo muito frio + muitos raios
  * movimento = deslocamento da célula em 10 min  ->  polígono em cone pra onde ela vai (45 min)
NÃO é alerta oficial. É uma estimativa automática.
"""
import io, json, math, os, re, sys, time, datetime as dt
import numpy as np, requests
from scipy import ndimage as ndi

sys.path.insert(0, os.path.dirname(__file__))
import satelite as S

CEL_VER = "c1"
W_, E_, S_, N_ = -130.0, -30.0, -56.0, 55.0   # V3.57: todas as Américas que o GOES-19 vê
RES = 0.02                       # ~2 km
T_CELL = 221.0                   # -52 °C
MIN_PX = 80                      # ~320 km²
LEAD_MIN = 45                    # polígono cobre os próximos 45 min
KM_LAT = 111.2

LAT = np.arange(N_ - RES / 2, S_, -RES)
LON = np.arange(W_ + RES / 2, E_, RES)

def tk_grid(key):
    """Temperatura de brilho (K) da banda 13 numa grade lat/lon regular de 0,02°."""
    f = S.open_remote(key, "/tmp/cel.nc"); p = S.proj_params(f)
    g = S.Grid(f, p, W_, E_, S_, N_, smooth=0.0, fill=300.0)
    f.close(); os.remove("/tmp/cel.nc")
    out = np.empty((len(LAT), len(LON)), np.float32)
    for r0 in range(0, len(LAT), 400):
        la = LAT[r0:r0 + 400]
        LO, LA = np.meshgrid(LON, la)
        gx, gy = S.geos_xy(LA, LO, p)
        out[r0:r0 + len(la)] = g.sample(gx, gy)
    return np.nan_to_num(out, nan=300.0)

def idx(lat, lon):
    i = np.floor((N_ - np.asarray(lat)) / RES).astype(int)
    j = np.floor((np.asarray(lon) - W_) / RES).astype(int)
    return i, j

T_CORE = 211.0                   # -62 °C: núcleos dentro de sistemas grandes
BIG_PX = 1500                    # > ~6000 km²: separa em núcleos

def label_cells(tk):
    """Células: áreas < -52 °C; as muito grandes (sistemas) são separadas pelos núcleos < -62 °C."""
    sm = ndi.uniform_filter(tk, 3)
    lab, n = ndi.label(sm < T_CELL)
    if n == 0:
        return lab, 0
    sizes = ndi.sum(np.ones_like(tk), lab, index=np.arange(1, n + 1))
    big = np.isin(lab, np.where(sizes > BIG_PX)[0] + 1)
    if big.any():
        core, nc = ndi.label((sm < T_CORE) & big)
        if nc:
            cs = ndi.sum(np.ones_like(tk), core, index=np.arange(1, nc + 1))
            core[np.isin(core, np.where(cs < 25)[0] + 1)] = 0
            # cada núcleo cresce um pouco (até ~10 km) dentro do sistema
            dist, (ii, jj) = ndi.distance_transform_edt(core == 0, return_indices=True)
            grown = np.where((dist <= 5) & big, core[ii, jj], 0)
            lab = np.where(big, 0, lab)
            lab = np.where(grown > 0, grown + n, lab)
            n = n + nc
    return lab, n

def cells(tk):
    lab, n = label_cells(tk)
    if n == 0:
        return lab, []
    sizes = ndi.sum(np.ones_like(tk), lab, index=np.arange(1, n + 1))
    keep = np.where(sizes >= MIN_PX)[0] + 1
    out = []
    # bigorna em volta (média de 31x31 px só dos pixels frios) para achar o topo emergente
    cold = (tk < 235).astype(np.float32)
    num = ndi.uniform_filter(np.where(cold > 0, tk, 0), 31); den = ndi.uniform_filter(cold, 31)
    anvil = np.where(den > 0.05, num / np.maximum(den, 1e-3), 300)
    objs = ndi.find_objects(lab)
    for k in keep:
        sl = objs[k - 1]; m = lab[sl] == k; t = tk[sl]
        ii, jj = np.nonzero(m)
        w = np.clip(T_CELL - t[m], 0.5, None)
        ci = (ii * w).sum() / w.sum() + sl[0].start; cj = (jj * w).sum() / w.sum() + sl[1].start
        tmin = float(t[m].min())
        diff = (anvil[sl] - t)
        ot = m & (t < 210) & (diff > 6)
        ots = []
        if ot.any():
            oi, oj = np.nonzero(ot)
            o = np.argmin(t[ot]); ots.append((oi[o] + sl[0].start, oj[o] + sl[1].start, float(diff[ot][o])))
        out.append({"k": int(k), "ci": float(ci), "cj": float(cj), "px": int(m.sum()), "tmin": tmin, "ot": ots, "sl": sl})
    return lab, out

def to_latlon(i, j):
    return N_ - (i + 0.5) * RES, W_ + (j + 0.5) * RES

def km(dlat, dlon, lat):
    return dlat * KM_LAT, dlon * KM_LAT * math.cos(math.radians(lat))

def match(now, prev, dt_min):
    """Movimento de cada célula: centro agora - centro da célula mais perto 10 min antes."""
    for c in now:
        la, lo = to_latlon(c["ci"], c["cj"]); best = None
        for q in prev:
            pla, plo = to_latlon(q["ci"], q["cj"])
            dy, dx = km(la - pla, lo - plo, la); d = math.hypot(dx, dy)
            if d < 16 and (best is None or d < best[0]):
                best = (d, dx, dy)
        c["v"] = None
        if best and best[0] < 120 * dt_min / 60 + 5:
            c["v"] = (best[1] / dt_min, best[2] / dt_min)   # km/min (leste, norte)
    # quem não achou par usa a média das vizinhas (vento que leva as tempestades)
    for c in now:
        if c["v"] is None:
            la, lo = to_latlon(c["ci"], c["cj"]); vs = []
            for q in now:
                if q["v"] is not None:
                    qa, qo = to_latlon(q["ci"], q["cj"]); dy, dx = km(la - qa, lo - qo, la)
                    if math.hypot(dx, dy) < 300: vs.append(q["v"])
            c["vn"] = (float(np.median([v[0] for v in vs])), float(np.median([v[1] for v in vs]))) if len(vs) >= 2 else None

def flashes_in(lab, k, pts):
    if not len(pts):
        return 0
    i, j = idx(pts[:, 0], pts[:, 1])
    ok = (i >= 0) & (i < lab.shape[0]) & (j >= 0) & (j < lab.shape[1])
    return int((lab[i[ok], j[ok]] == k).sum())

def polygon(c, la, lo):
    r = min(40.0, math.sqrt(c["px"] * (RES * KM_LAT) ** 2 / math.pi))     # raio da célula em km (no máximo 40)
    v = c.get("v") or c.get("vn")
    def pt(e, n):
        return [round(la + n / KM_LAT, 3), round(lo + e / (KM_LAT * math.cos(math.radians(la))), 3)]
    if not v or math.hypot(*v) < 0.08:   # parada (< 5 km/h): área em volta
        rr = r * 1.1   # V3.55: parada = quadrado (nada de círculo)
        return [pt(-rr, rr), pt(rr, rr), pt(rr, -rr), pt(-rr, -rr)], None
    sp = math.hypot(*v); ue, un = v[0] / sp, v[1] / sp; pe, pn = -un, ue
    run = sp * LEAD_MIN
    back, front = r * 0.9, r + run
    wb, wf = r * 0.9, r * 0.9 + run * 0.35
    poly = [pt(-back * ue + wb * pe, -back * un + wb * pn), pt(front * ue + wf * pe, front * un + wf * pn),
            pt(front * ue - wf * pe, front * un - wf * pn), pt(-back * ue - wb * pe, -back * un - wb * pn)]
    head = (math.degrees(math.atan2(ue, un)) + 360) % 360
    return poly, {"kmh": round(sp * 60), "dir": round(head)}

def analyse(tk, prev_tk, dt_min, f10, f30):
    """f10: raios (lat,lon) dos últimos 10 min; f30: dos 20 min antes deles."""
    lab, now = cells(tk)
    if prev_tk is not None:
        _, prev = cells(prev_tk); match(now, prev, dt_min)
    out = []
    for c in now:
        n10 = flashes_in(lab, c["k"], f10); n20 = flashes_in(lab, c["k"], f30)
        prev10 = n20 / 2.0
        jump = n10 >= 15 and n10 >= 2 * max(prev10, 5)
        la0, _ = to_latlon(c["ci"], c["cj"])
        trop = abs(la0) < 15        # nos trópicos os topos são sempre mais frios e com raio: exige bem mais
        ot = c["ot"][0] if c["ot"] and c["ot"][0][2] > (12 if trop else 10) else None
        # V3.64: mais rigoroso (antes chuva comum virava "forte" e forte virava "severa")
        hail = bool(ot) and abs(la0) > 12 and c["tmin"] < 198 and n10 >= 60
        lvl = 0
        if c["tmin"] < (203 if trop else 208) and n10 >= (40 if trop else 15): lvl = 1
        if lvl and ((ot and n10 >= (80 if trop else 30)) or n10 >= (200 if trop else 100)): lvl = 2
        if lvl == 2 and ((ot and jump and n10 >= 60) or (hail and n10 >= 80)): lvl = 3
        if lvl == 0:
            continue
        la, lo = to_latlon(c["ci"], c["cj"])
        poly, mv = polygon(c, la, lo)
        icons = []
        if ot:
            ola, olo = to_latlon(ot[0], ot[1]); icons.append({"t": "ot", "p": [round(ola, 3), round(olo, 3)]})
        if jump: icons.append({"t": "jump", "p": [round(la, 3), round(lo, 3)]})
        if hail:
            ola, olo = to_latlon(ot[0], ot[1]); icons.append({"t": "hail", "p": [round(ola, 3), round(olo, 3)]})
        out.append({"l": lvl, "c": [round(la, 3), round(lo, 3)], "poly": poly, "mv": mv, "tmin": round(c["tmin"] - 273.15),
                    "r10": n10, "r20": n20, "ic": icons, "km2": int(c["px"] * (RES * KM_LAT) ** 2)})
    out.sort(key=lambda x: -x["l"])
    return out

# ---------------------------------------------------------------- raios de uma janela qualquer (teste)
def glm_window(t0_ms, t1_ms):
    keys = []
    for back in (1, 0):
        t = dt.datetime.utcfromtimestamp(t1_ms / 1000) - dt.timedelta(hours=back)
        prefix = f"{S.GLM_PRODUCT}/{t:%Y}/{t.timetuple().tm_yday:03d}/{t:%H}/OR_{S.GLM_PRODUCT}_G19"
        r = requests.get(S.BUCKET, params={"list-type": "2", "prefix": prefix}, timeout=30); r.raise_for_status()
        keys += re.findall(r"<Key>([^<]+\.nc)</Key>", r.text)
    pts = []
    for k in sorted(set(keys)):
        if t0_ms <= S.glm_time(k) < t1_ms:
            pts += S.glm_read(k)
    return np.array([(a, b) for a, b, _ in pts], np.float32).reshape(-1, 2), np.array([t for _, _, t in pts])

def test():
    from PIL import Image, ImageDraw
    os.makedirs("testes", exist_ok=True)
    for when_s in os.environ.get("CEL_TEST_T", "2026-12-06T21:00").split(","):
        at = dt.datetime.fromisoformat(when_s)
        ks = [k for k in S.list_keys_hour(S.IR_BAND, at) if S.stamp_of(k)[2].minute == at.minute]
        kp = [k for k in S.list_keys_hour(S.IR_BAND, at - dt.timedelta(minutes=10)) if S.stamp_of(k)[2].minute == (at - dt.timedelta(minutes=10)).minute]
        if not ks or not kp:
            print("sem arquivo", at); continue
        st, ms, when = S.stamp_of(ks[0])
        t = time.time(); tk = tk_grid(ks[0]); tp = tk_grid(kp[0]); print(f"  grades em {time.time()-t:.0f}s")
        pts, tt = glm_window(ms - 30 * 60000, ms + 5 * 60000)
        f10 = pts[tt >= ms - 5 * 60000] if len(pts) else pts
        f30 = pts[(tt >= ms - 25 * 60000) & (tt < ms - 5 * 60000)] if len(pts) else pts
        t = time.time(); res = analyse(tk, tp, 10, f10, f30); print(f"  análise {time.time()-t:.1f}s: {len(res)} células, raios {len(f10)}/{len(f30)}")
        for c in res[:15]:
            print("   ", c["l"], c["c"], c["mv"], c["tmin"], "°C raios", c["r10"], c["r20"], [i["t"] for i in c["ic"]])
        json.dump(res, open(f"testes/cel_{st}.json", "w"))
        # imagem do Sul do Brasil / Argentina / Paraguai
        bw, be, bs, bn = -66.0, -44.0, -36.0, -18.0
        i0, j0 = idx(bn, bw); i1, j1 = idx(bs, be)
        sub = tk[i0:i1, j0:j1]
        g = np.clip((310 - sub) / (310 - 190), 0, 1); g = (g ** 0.8 * 235 + 15).astype(np.uint8)
        im = Image.fromarray(g).convert("RGB")
        cold = sub < 221
        a = np.asarray(im).copy(); a[cold] = (a[cold] * 0.5 + np.array([40, 90, 200]) * 0.5).astype(np.uint8)
        a[sub < 205] = (230, 60, 60); im = Image.fromarray(a); d = ImageDraw.Draw(im)
        for x, y in zip(*idx(f10[:, 0], f10[:, 1])) if len(f10) else []:
            xx, yy = y - j0, x - i0
            if 0 <= xx < im.width and 0 <= yy < im.height: d.point((xx, yy), fill=(255, 255, 255))
        col = {1: (255, 210, 0), 2: (255, 130, 0), 3: (255, 30, 30)}
        P = lambda la, lo: (float((lo - bw) / RES), float((bn - la) / RES))
        for c in res:
            d.polygon([P(*q) for q in c["poly"]], outline=col[c["l"]], width=3)
            for ic in c["ic"]:
                x, y = P(*ic["p"]); s = 9
                if ic["t"] == "ot": d.polygon([(x, y - s), (x - s, y + s * .7), (x + s, y + s * .7)], fill=(255, 40, 40), outline=(255, 255, 255))
                if ic["t"] == "jump": d.polygon([(x - s, y - s * .7), (x + s, y - s * .7), (x, y + s)], fill=(255, 230, 0), outline=(0, 0, 0))
                if ic["t"] == "hail": d.polygon([(x, y - s), (x + s, y), (x, y + s), (x - s, y)], fill=(90, 255, 120), outline=(0, 0, 0))
        im.save(f"testes/cel_{st}.png")

if __name__ == "__main__":
    test()
