"""
Inflow · robô do satélite COR NATURAL (GOES-19)
------------------------------------------------
Igual ao infravermelho T2 (quadradinhos z2–z6, pixel real, sem borrar), mas em cor:
  de dia  -> cor verdadeira: vermelho = C02, azul = C01, verde "feito" com C01+C02+C03 (igual NOAA/CIRA)
  de noite-> nuvens em cinza-azulado pelo infravermelho (C13) sobre fundo escuro
Usa o produto ABI-L2-MCMIPF (todas as bandas juntas, 2 km), 1 arquivo por quadro.
Grava no KV:  cor-<quadro>-<versão>.pack  (mesmo formato SWT2 do T2)  +  cor.json (lista de quadros)
"""
import io, json, math, os, re, sys, time, datetime as dt
import numpy as np, requests
from PIL import Image

sys.path.insert(0, os.path.dirname(__file__))
import satelite as S

COR_VER = "c1"
PRODUCT = "ABI-L2-MCMIPF"
ZMIN, ZMAX = 2, 6
HOURS = float(os.environ.get("COR_HOURS", "12"))
TTL = int((HOURS + 2) * 3600)
MAX_FRAMES = int(HOURS * 6) + 1
MAX_PER_RUN = 6
Q = int(os.environ.get("COR_Q", "62"))
SPEED = int(os.environ.get("COR_SPEED", "7"))
# área (a mesma do infravermelho, só o GOES-19)
W_, E_, S_, N_ = -135.0, -25.0, -57.0, 60.0
# z6 (o mais detalhado) só aqui: América do Sul e um pouco do Caribe
Z6_BOX = tuple(float(x) for x in os.environ.get("COR_Z6", "-95,-25,-57,15").split(","))
MOS_W, MOS_H = 8192, 12288          # mesmo sistema de quadradinhos do T2 (z6: x 0..31, y 0..47)
RAYK = float(os.environ.get("COR_RAYK", "0.9"))
SAT_LON = -75.2

# ---------------------------------------------------------------- arquivos
def list_keys(hours, sat="G19", at=None):
    now = at or dt.datetime.utcnow(); keys = []
    bucket = S.BUCKET18 if sat == "G18" else S.BUCKET
    for back in range(0, int(math.ceil(hours)) + 1):
        t = now - dt.timedelta(hours=back)
        prefix = f"{PRODUCT}/{t:%Y}/{t.timetuple().tm_yday:03d}/{t:%H}/OR_{PRODUCT}-M6_{sat}"
        r = requests.get(bucket, params={"list-type": "2", "prefix": prefix}, timeout=30)
        r.raise_for_status()
        keys += re.findall(r"<Key>([^<]+\.nc)</Key>", r.text)
    return sorted(set(keys), reverse=True)

class Bands:
    def __init__(self, f, p, w, e, s, n):
        self.g = {}
        for b in ("C01", "C02", "C03", "C13"):
            self.g[b] = S.Grid(f, p, w, e, s, n, smooth=0.0, fill=(300.0 if b == "C13" else 0.0), var="CMI_" + b)

# ---------------------------------------------------------------- cor
def smooth(x):
    return S.smoothstep(x)

# realce do "true color" (igual geo2grid/CIRA): estica os escuros, segura os claros
_TC_X = np.array([0, 25, 55, 100, 255], np.float32) / 255
_TC_Y = np.array([0, 90, 140, 175, 255], np.float32) / 255
def tc_curve(v):
    return np.interp(np.clip(v, 0, 1), _TC_X, _TC_Y)

def view_cos(lat, lon):
    la = np.radians(lat); dl = np.radians(lon - SAT_LON)
    cg = np.cos(la) * np.cos(dl); g = np.arccos(np.clip(cg, -1, 1))
    vza = np.arctan2(np.sin(g), cg - 6371.0 / 42164.0)
    return np.clip(np.cos(vza), 0.05, 1)

def colors(LAT, LON, gx, gy, B, when):
    """RGB uint8 (h,w,3) + máscara de dado válido."""
    c13 = B.g["C13"].sample(gx, gy)
    ok = np.isfinite(c13)
    tk = np.nan_to_num(c13, nan=300.0)
    cz = S.cos_zenith(LAT, LON, when)
    wday = smooth((cz - 0.02) / 0.20)
    h, w = LAT.shape
    rgb = np.zeros((h, w, 3), np.float32)
    # ---- noite: nuvens pelo infravermelho
    a = smooth((288.0 - tk) / 55.0) ** 0.85
    lum = 0.30 + 0.70 * smooth((268.0 - tk) / 60.0)
    night_bg = np.array([10, 15, 30], np.float32) / 255
    cloud = np.stack([lum * 0.92, lum * 0.95, lum * 1.0], -1)
    night = night_bg * (1 - a[..., None]) + cloud * a[..., None]
    rgb[:] = night
    if np.any(wday > 0):
        r = np.nan_to_num(B.g["C02"].sample(gx, gy), nan=0.0)
        b = np.nan_to_num(B.g["C01"].sample(gx, gy), nan=0.0)
        n = np.nan_to_num(B.g["C03"].sample(gx, gy), nan=0.0)
        czc = np.clip(cz, 0.22, 1.0); cv = view_cos(LAT, LON)
        air = np.minimum(1.0 / czc + 1.0 / cv, 6.0)
        # Rayleigh (céu azulado) aproximado, para o chão não ficar lavado de azul
        r = r - RAYK * 0.058 * 0.11 * air
        b = b - RAYK * 0.19 * 0.11 * air
        n = n - RAYK * 0.02 * 0.11 * air
        r, b, n = np.maximum(r, 0) / czc, np.maximum(b, 0) / czc, np.maximum(n, 0) / czc
        g = 0.45 * r + 0.10 * n + 0.45 * b
        day = np.stack([tc_curve(r), tc_curve(g), tc_curve(b)], -1)
        rgb = night * (1 - wday[..., None]) + day * wday[..., None]
    return np.clip(rgb * 255 + 0.5, 0, 255).astype(np.uint8), ok

def render(z, box, p, B, when):
    x0, y0, x1, y1 = box
    Wd, Hh = x1 - x0, y1 - y0; N = 256 * 2 ** z
    out = np.zeros((Hh, Wd, 3), np.uint8); mask = np.zeros((Hh, Wd), bool)
    lon = (np.arange(x0, x1) + 0.5) / N * 360 - 180
    for r0 in range(0, Hh, 384):
        rows = np.arange(y0 + r0, min(y1, y0 + r0 + 384)) + 0.5
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * rows / N))))
        LON, LAT = np.meshgrid(lon, lat)
        gx, gy = S.geos_xy(LAT, LON, p)
        c, ok = colors(LAT, LON, gx, gy, B, when)
        out[r0:r0 + len(rows)] = c; mask[r0:r0 + len(rows)] = ok
    return out, mask

def tile_bytes(a, m):
    b = io.BytesIO()
    if m.all():
        Image.fromarray(a, "RGB").save(b, "AVIF", quality=Q, speed=SPEED)
    else:
        rgba = np.dstack([a, (m * 255).astype(np.uint8)])
        Image.fromarray(rgba, "RGBA").save(b, "AVIF", quality=Q, speed=SPEED)
    return b.getvalue()

def make_pack(p, B, when):
    t = time.time()
    tiles, blobs, off, sizes = {}, [], 0, {}
    # z5 da área toda (direto do satélite) e z6 só na América do Sul; z4..z2 = pegando 1 pixel a cada 2 (pixel real)
    levels = {}
    for z, (w, e, s, n) in ((6, Z6_BOX), (5, (W_, E_, S_, N_))):
        box = S.pixel_box(z, w, e, s, n)
        img, m = render(z, box, p, B, when)
        sh = 6 - z
        mos = np.zeros((MOS_H >> sh, MOS_W >> sh, 3), np.uint8); mm = np.zeros((MOS_H >> sh, MOS_W >> sh), bool)
        x0, y0, x1, y1 = box
        x1 = min(x1, MOS_W >> sh); y1 = min(y1, MOS_H >> sh)
        mos[y0:y1, x0:x1] = img[:y1 - y0, :x1 - x0]; mm[y0:y1, x0:x1] = m[:y1 - y0, :x1 - x0]
        levels[z] = (mos, mm)
        print(f"  z{z}: {img.shape[1]}x{img.shape[0]} px em {time.time()-t:.1f}s")
    mos, mm = levels[5]
    for z in (4, 3, 2):
        mos = mos[1::2, 1::2]; mm = mm[1::2, 1::2]
        levels[z] = (mos, mm)
    for z in range(ZMAX, ZMIN - 1, -1):
        mos, mm = levels[z]
        H, Wd = mm.shape
        for ty in range(H // 256):
            for tx in range(Wd // 256):
                m = mm[ty * 256:(ty + 1) * 256, tx * 256:(tx + 1) * 256]
                if not m.any():
                    continue
                b = tile_bytes(mos[ty * 256:(ty + 1) * 256, tx * 256:(tx + 1) * 256], m)
                tiles[f"{z}/{tx}/{ty}"] = [off, len(b)]; blobs.append(b); off += len(b)
                sizes[z] = sizes.get(z, 0) + len(b)
    head = json.dumps({"v": COR_VER, "zmin": ZMIN, "zmax": ZMAX, "t": tiles}, separators=(",", ":")).encode()
    data = b"SWT2" + len(head).to_bytes(4, "little") + head + b"".join(blobs)
    print(f"  COR: {len(tiles)} quadradinhos, {len(data)/1e6:.2f} MB (" + ", ".join(f"z{z} {s/1e6:.2f}" for z, s in sorted(sizes.items())) +
          f"), total {time.time()-t:.1f}s")
    return data, levels

def process(key, stamp, when, dry=False):
    print("Cor natural", stamp)
    f = S.open_remote(key, "/tmp/mcmip.nc"); p = S.proj_params(f)
    B = Bands(f, p, W_, E_, S_, N_)
    f.close(); os.remove("/tmp/mcmip.nc")
    data, levels = make_pack(p, B, when)
    if len(data) > 24.5e6:
        raise RuntimeError("Pacote de cor grande demais para o KV.")
    if not dry:
        S.kv_put(f"cor-{stamp}-{COR_VER}.pack", data, "application/octet-stream", TTL)
    return data, levels

def save_index(frames):
    frames = sorted({fr["stamp"]: fr for fr in frames}.values(), key=lambda fr: fr["time"])
    if frames:
        lim = frames[-1]["time"] - HOURS * 3600 * 1000 - 60000
        frames = [fr for fr in frames if fr["time"] >= lim]
    index = {"updated": int(time.time() * 1000), "satellite": "GOES-19", "v": COR_VER, "zmin": ZMIN, "zmax": ZMAX,
             "hours": HOURS, "fmt": "avif", "z6": list(Z6_BOX), "frames": frames}
    S.kv_put("cor.json", json.dumps(index, separators=(",", ":")), "application/json")
    return frames

def main():
    keys = list_keys(HOURS + 1)
    if not keys:
        raise SystemExit("Nenhum arquivo MCMIPF encontrado.")
    newest = S.stamp_of(keys[0])[1]
    keys = [k for k in keys if S.stamp_of(k)[1] >= newest - HOURS * 3600 * 1000][:MAX_FRAMES]
    index = S.kv_get_json("cor.json") or {}
    frames = [fr for fr in index.get("frames", []) if index.get("v") == COR_VER]
    have = {fr["stamp"] for fr in frames}
    todo = [(k, *S.stamp_of(k)) for k in keys if S.stamp_of(k)[0] not in have]
    if not todo:
        print("Cor: nada novo."); return 0
    full = len(todo) > MAX_PER_RUN
    todo = todo[:MAX_PER_RUN]
    dirty = 0
    for i, (key, stamp, ms, when) in enumerate(todo):
        try:
            process(key, stamp, when)
        except Exception as e:
            print("  falhou:", e); continue
        frames.append({"stamp": stamp, "time": ms}); dirty += 1
        if i == 0 or dirty >= 2:
            frames = save_index(frames); dirty = 0
    if dirty:
        frames = save_index(frames)
    print("Cor pronta:", len(frames), "quadros")
    return MAX_PER_RUN if full else 1

def test():
    """Sem gravar: 3 horários (dia, fim de tarde, noite) -> imagens em testes/."""
    os.makedirs("testes", exist_ok=True)
    today = dt.datetime.utcnow()
    for hh in [int(x) for x in os.environ.get("COR_TEST_H", "16,21,2").split(",")]:
        at = today.replace(hour=hh, minute=50)
        if at > today: at -= dt.timedelta(days=1)
        ks = [k for k in list_keys(0, at=at)]
        if not ks: print("sem arquivo", at); continue
        k = ks[-1]; stamp, ms, when = S.stamp_of(k)
        t = time.time(); data, lv = process(k, stamp, when, dry=True); print(f"  tempo total {time.time()-t:.1f}s")
        mos, mm = lv[4]
        # z4: América do Sul (x 3..7, y 7..11 em z4)
        Image.fromarray(mos[7 * 256:12 * 256, 3 * 256:7 * 256]).save(f"testes/cor_{hh:02d}_z4.png")
        mos, mm = lv[6]   # z6: RS e SC
        Image.fromarray(mos[36 * 256:39 * 256, 21 * 256:24 * 256]).save(f"testes/cor_{hh:02d}_z6_rs.png")
        hn = int.from_bytes(data[4:8], "little"); head = json.loads(data[8:8 + hn]); o = head["t"].get("6/22/37")
        if o:
            Image.open(io.BytesIO(data[8 + hn + o[0]:8 + hn + o[0] + o[1]])).save(f"testes/cor_{hh:02d}_tile_avif.png")

def loop(minutes):
    fim = time.time() + minutes * 60
    while True:
        more = 0
        try:
            more = main() or 0
        except SystemExit as e:
            print(e)
        except Exception as e:
            print("Rodada falhou:", e)
        if time.time() + (60 if more >= MAX_PER_RUN else 120) > fim:
            break
        time.sleep(5 if more >= MAX_PER_RUN else 120)

if __name__ == "__main__":
    if os.environ.get("COR_TEST"):
        test()
    else:
        mins = float(os.environ.get("LOOP_MINUTES", "0") or 0)
        loop(mins) if mins > 0 else main()
