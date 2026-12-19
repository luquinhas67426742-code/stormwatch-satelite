"""
StormWatch Atlas · robô do satélite HD + raios GLM (versão 11)
-------------------------------------------------
A cada 10 minutos (GitHub Actions):
 1. acha os arquivos mais novos do GOES-19 (disco completo, bucket público da NOAA na Amazon):
      C13 = infravermelho 10,3 µm (2 km)  -> dia e noite
      C02 = visível 0,64 µm (500 m)       -> só de dia
 2. lê SÓ o pedaço da América do Sul (não usa o disco inteiro);
 3. reprojeta para o mapa (Web Mercator, EPSG:3857) com interpolação BICÚBICA:
      - imagem da América do Sul inteira em z6 (~2 km por pixel)
      - imagem de DETALHE do Sul/Sudeste/Centro-Oeste em z8 (~500 m por pixel, ~3700x4400 px)
 4. de dia: visível (C02) em tons de cinza + infravermelho colorido por cima só nos topos frios
    (tempestades); à noite: só o infravermelho, suavizado. A transição no terminador é gradual;
 5. o fundo sem nuvem (solo quente / céu limpo) fica 100% transparente, com borda suave nas nuvens;
 6. salva as imagens WebP + index.json no Cloudflare KV, que o site lê.
Variáveis (segredos do GitHub): CF_API_TOKEN, CF_ACCOUNT_ID, CF_KV_NAMESPACE
"""
import io, json, math, os, re, sys, time, datetime as dt
import numpy as np, requests
from PIL import Image
from scipy.ndimage import map_coordinates, gaussian_filter

BUCKET = "https://noaa-goes19.s3.amazonaws.com"
BUCKET18 = "https://noaa-goes18.s3.amazonaws.com"   # V16: GOES-18 (GOES-Oeste) para o oeste da América do Norte
BLEND = 4.0                                             # V18: largura (graus) da emenda suave entre os dois satélites
WEST_CUT = -106.0                                       # a oeste disso usa o GOES-18 (fica mais perto da vertical, sem esticar)
PRODUCT = "ABI-L2-CMIPF"            # Cloud and Moisture Imagery, disco completo (a cada 10 min)
IR_BAND, VIS_BAND = "C13", "C02"
# V15: as Américas (do sul da Argentina ao sul do Canadá), imagem base z6
WEST, EAST, SOUTH, NORTH = -135.0, -25.0, -57.0, 72.0   # V17: Canadá inteiro (até 72°N)
BASE_Z = 6
# recorte de detalhe (z8 ≈ 500-600 m por pixel): Sul, Sudeste, MS, GO e DF — o pixel real do GOES aparece
# nítido, no formato dele (V2.37: voltou depois do teste com z7, que transformava o pixel em retângulo)
D_WEST, D_EAST, D_SOUTH, D_NORTH = -58.0, -38.0, -34.5, -14.0
DETAIL_Z = 8
KEEP_FRAMES = 18                     # 3 horas de passado (1 quadro a cada 10 min)
MAX_PER_RUN = 8                      # quadros novos por rodada (o visível é pesado)
TTL = 4 * 3600                       # o KV apaga sozinho depois de 4 h
LONG_TTL = 13 * 3600                 # V21: 1 quadro por hora (os de hh:00) fica 12 h, pro período de 6 h e 12 h do site
LONG_HOURS = 12
def keeper(stamp):
    return stamp[10:12] == "00"
AK_W, AK_E, AK_S, AK_N = -170.0, -135.0, 51.0, 72.0     # V19: Alasca, só GOES-18, num arquivo separado (limite de 25 MB do KV)
# V2.14 do site: de dia NÃO mistura mais o visível (deixava as nuvens granuladas). Fica igual à noite.
# Pra voltar a usar o visível: variável SAT_DAYVIS=1.
DAY_VIS = os.environ.get("SAT_DAYVIS", "0") == "1"
LOSSY_Q = 86                           # V3.10: qualidade do WebP com perda (86 = quase igual ao original, ~4-6x menor)
VERSION = "hd17"                      # V2.39: dado bruto (o site desenha o pixel real) + base z6                      # muda quando o desenho muda (força refazer as imagens)

# ---------------------------------------------------------------- utilidades de mapa
def merc_y(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

def pixel_box(z, w, e, s, n):
    """Retângulo em pixels Web Mercator do zoom z que cobre a área (alinhado a 256)."""
    N = 256 * 2 ** z
    x0 = math.floor((w + 180) / 360 * N / 256) * 256
    x1 = math.ceil((e + 180) / 360 * N / 256) * 256
    y0 = math.floor((1 - merc_y(n) / math.pi) / 2 * N / 256) * 256
    y1 = math.ceil((1 - merc_y(s) / math.pi) / 2 * N / 256) * 256
    return x0, y0, x1, y1

def box_bounds(z, box):
    N = 256 * 2 ** z
    x0, y0, x1, y1 = box
    lon = lambda x: x / N * 360 - 180
    lat = lambda y: math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * y / N))))
    return [lat(y1), lon(x0), lat(y0), lon(x1)]  # sul, oeste, norte, leste

def smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)

def cos_zenith(lat, lon, when):
    """Cosseno do ângulo zenital do Sol (aproximação NOAA, erro < 0,5°)."""
    doy = when.timetuple().tm_yday
    hour = when.hour + when.minute / 60 + when.second / 3600
    g = 2 * math.pi / 365 * (doy - 1 + (hour - 12) / 24)
    decl = (0.006918 - 0.399912 * math.cos(g) + 0.070257 * math.sin(g) - 0.006758 * math.cos(2 * g)
            + 0.000907 * math.sin(2 * g) - 0.002697 * math.cos(3 * g) + 0.00148 * math.sin(3 * g))
    eqt = 229.18 * (0.000075 + 0.001868 * math.cos(g) - 0.032077 * math.sin(g)
                    - 0.014615 * math.cos(2 * g) - 0.040849 * math.sin(2 * g))
    ha = np.radians((hour * 60 + eqt + 4 * lon) / 4 - 180)
    la = np.radians(lat)
    return np.sin(la) * math.sin(decl) + np.cos(la) * math.cos(decl) * np.cos(ha)

# ---------------------------------------------------------------- lista de arquivos no S3
def list_keys(band, hours=4, sat="G19"):
    now = dt.datetime.utcnow(); keys = []
    bucket = BUCKET18 if sat == "G18" else BUCKET
    for back in range(0, hours):
        t = now - dt.timedelta(hours=back)
        prefix = f"{PRODUCT}/{t:%Y}/{t.timetuple().tm_yday:03d}/{t:%H}/OR_{PRODUCT}-M6{band}_{sat}"
        r = requests.get(bucket, params={"list-type": "2", "prefix": prefix}, timeout=30)
        r.raise_for_status()
        keys += re.findall(r"<Key>([^<]+\.nc)</Key>", r.text)
    return sorted(set(keys), reverse=True)

def scan_start(key):
    return re.search(r"_s(\d{13,14})", key).group(1)[:13]

def stamp_of(key):
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})", key)
    y, j, H, M, S = map(int, m.groups())
    t = dt.datetime(y, 1, 1, H, M, S) + dt.timedelta(days=j - 1)
    return t.strftime("%Y%m%d%H%M%S"), int(t.replace(tzinfo=dt.timezone.utc).timestamp() * 1000), t

# Paleta "Weathernerds" (esquema IR colorido do weathernerds.org), lida da barra de cores deles.
IR_STOPS = [(49.1, (6, 6, 6)),
    (48.5, (6, 6, 6)),
    (47.5, (11, 11, 11)),
    (46.6, (13, 13, 13)),
    (45.3, (16, 16, 16)),
    (44.4, (19, 19, 19)),
    (43.4, (22, 22, 22)),
    (42.5, (24, 24, 24)),
    (41.5, (27, 27, 27)),
    (40.3, (30, 30, 30)),
    (39.3, (33, 33, 33)),
    (38.4, (35, 35, 35)),
    (37.4, (38, 38, 38)),
    (36.5, (41, 41, 41)),
    (35.5, (44, 44, 44)),
    (34.3, (46, 46, 46)),
    (33.3, (49, 49, 49)),
    (32.4, (51, 51, 51)),
    (31.4, (54, 54, 54)),
    (30.5, (56, 56, 56)),
    (29.2, (59, 59, 59)),
    (28.3, (61, 61, 61)),
    (27.3, (64, 64, 64)),
    (26.4, (66, 66, 66)),
    (25.4, (69, 69, 69)),
    (24.5, (71, 71, 71)),
    (23.2, (75, 75, 75)),
    (22.3, (78, 78, 78)),
    (21.3, (81, 81, 81)),
    (20.4, (83, 83, 83)),
    (19.4, (86, 86, 86)),
    (18.2, (88, 88, 88)),
    (17.2, (91, 91, 91)),
    (16.3, (93, 93, 93)),
    (15.3, (96, 96, 96)),
    (14.4, (99, 99, 99)),
    (13.4, (102, 102, 102)),
    (12.2, (104, 104, 104)),
    (11.2, (107, 107, 107)),
    (10.3, (109, 109, 109)),
    (9.3, (112, 112, 112)),
    (8.4, (114, 114, 114)),
    (7.1, (117, 117, 117)),
    (6.2, (120, 120, 120)),
    (5.2, (123, 123, 123)),
    (4.3, (125, 125, 125)),
    (3.3, (128, 128, 128)),
    (2.4, (130, 130, 130)),
    (1.1, (133, 133, 133)),
    (0.2, (135, 135, 135)),
    (-0.8, (138, 138, 138)),
    (-1.7, (140, 140, 140)),
    (-2.6, (143, 143, 143)),
    (-3.9, (145, 145, 145)),
    (-4.9, (148, 148, 148)),
    (-5.8, (151, 151, 151)),
    (-6.8, (154, 154, 154)),
    (-7.7, (157, 157, 157)),
    (-8.6, (160, 160, 160)),
    (-9.9, (162, 162, 162)),
    (-10.9, (165, 165, 165)),
    (-11.8, (167, 167, 167)),
    (-12.7, (170, 170, 170)),
    (-13.7, (172, 172, 172)),
    (-15.0, (175, 175, 175)),
    (-15.9, (178, 178, 178)),
    (-16.8, (181, 181, 181)),
    (-17.8, (183, 183, 183)),
    (-18.7, (186, 186, 186)),
    (-19.7, (188, 188, 188)),
    (-20.9, (120, 213, 213)),
    (-21.9, (52, 238, 238)),
    (-22.8, (26, 225, 234)),
    (-23.8, (0, 211, 230)),
    (-24.7, (0, 186, 217)),
    (-26.0, (0, 161, 203)),
    (-26.9, (0, 136, 190)),
    (-27.9, (0, 111, 176)),
    (-28.8, (0, 86, 162)),
    (-29.8, (0, 61, 148)),
    (-30.7, (0, 33, 130)),
    (-32.0, (0, 4, 112)),
    (-32.9, (0, 25, 103)),
    (-33.9, (0, 46, 93)),
    (-34.8, (0, 69, 83)),
    (-35.8, (0, 91, 73)),
    (-36.7, (0, 115, 63)),
    (-38.0, (0, 138, 52)),
    (-38.9, (0, 160, 43)),
    (-39.9, (0, 181, 34)),
    (-40.8, (0, 202, 24)),
    (-41.8, (0, 222, 14)),
    (-43.0, (14, 239, 7)),
    (-44.0, (28, 255, 0)),
    (-44.9, (52, 255, 0)),
    (-45.9, (75, 255, 0)),
    (-46.8, (98, 255, 0)),
    (-48.1, (121, 255, 0)),
    (-49.0, (144, 255, 0)),
    (-50.0, (167, 254, 0)),
    (-50.9, (194, 255, 0)),
    (-51.9, (220, 255, 0)),
    (-52.8, (237, 241, 0)),
    (-54.1, (254, 227, 0)),
    (-55.0, (255, 203, 0)),
    (-56.0, (255, 178, 0)),
    (-56.9, (255, 153, 0)),
    (-57.9, (255, 127, 0)),
    (-59.1, (255, 102, 0)),
    (-60.1, (255, 77, 0)),
    (-61.0, (255, 50, 0)),
    (-62.0, (255, 22, 0)),
    (-62.9, (236, 11, 0)),
    (-63.8, (216, 0, 0)),
    (-65.1, (187, 0, 0)),
    (-66.1, (157, 0, 0)),
    (-67.0, (132, 0, 0)),
    (-67.9, (106, 0, 0)),
    (-68.9, (81, 0, 0)),
    (-69.8, (56, 0, 0)),
    (-71.1, (33, 5, 5)),
    (-72.1, (9, 9, 9)),
    (-73.0, (33, 33, 33)),
    (-73.9, (57, 57, 57)),
    (-74.9, (82, 82, 82)),
    (-76.2, (107, 107, 107)),
    (-77.1, (130, 130, 130)),
    (-78.0, (153, 153, 153)),
    (-79.0, (180, 180, 180)),
    (-79.9, (206, 206, 206)),
    (-81.2, (211, 201, 211)),
    (-82.1, (215, 196, 215)),
    (-83.1, (206, 177, 206)),
    (-84.0, (197, 157, 197)),
    (-85.0, (189, 138, 189)),
    (-85.9, (180, 118, 180)),
    (-87.2, (171, 98, 171)),
    (-88.1, (162, 77, 162)),
    (-89.1, (153, 57, 153)),
    (-90.0, (144, 37, 144))]

def ir_lut():
    t = np.arange(60, -111, -0.25)  # 0,25 °C por passo
    out = np.zeros((len(t), 3), np.float32)
    temps = np.array([a for a, _ in IR_STOPS]); cols = np.array([c for _, c in IR_STOPS], np.float32)
    for ch in range(3):
        out[:, ch] = np.interp(-t, -temps, cols[:, ch])
    return np.round(out).astype(np.float32)   # paleta Weathernerds exata, sem nenhuma mudança
LUT = ir_lut()
def ir_colors(tc):
    idx = np.clip(np.round((60 - tc) / 0.25), 0, len(LUT) - 1).astype(np.int64)
    return LUT[idx]

# ---------------------------------------------------------------- Cloudflare KV
def kv_url(key):
    return (f"https://api.cloudflare.com/client/v4/accounts/{os.environ['CF_ACCOUNT_ID']}"
            f"/storage/kv/namespaces/{os.environ['CF_KV_NAMESPACE']}/values/{key}")

def kv_headers():
    return {"Authorization": "Bearer " + os.environ["CF_API_TOKEN"]}

def kv_get_json(key):
    r = requests.get(kv_url(key), headers=kv_headers(), timeout=30)
    if r.status_code == 404:
        return None
    r.raise_for_status()
    return r.json()

KV_FULL_DAY = None   # V3.53: dia (UTC) em que o limite grátis de gravações acabou: para de tentar até virar o dia

def kv_put(key, data, content_type, ttl=None):
    global KV_FULL_DAY
    today = dt.datetime.utcnow().strftime("%Y%m%d")
    if KV_FULL_DAY == today:
        raise RuntimeError("limite diário de gravações do KV acabou (volta às 00:00 UTC)")
    params = {"expiration_ttl": ttl} if ttl else None
    for k in range(3):
        r = requests.put(kv_url(key), headers={**kv_headers(), "Content-Type": content_type},
                         params=params, data=data, timeout=180)
        if r.ok:
            return
        print("KV respondeu", r.status_code, r.text[:200])
        if r.status_code == 429 and "10048" in r.text:
            KV_FULL_DAY = today
            raise RuntimeError("limite diário de gravações do KV acabou (volta às 00:00 UTC)")
        time.sleep(3 * (k + 1))
    r.raise_for_status()

# ---------------------------------------------------------------- leitura GOES
def open_remote(key, path):
    import h5py
    t = time.time()
    with requests.get(f"{BUCKET18 if '_G18_' in key else BUCKET}/{key}", stream=True, timeout=180) as r:
        r.raise_for_status()
        with open(path, "wb") as out:
            for chunk in r.iter_content(8 * 1024 * 1024):
                out.write(chunk)
    print(f"  download {key.split('/')[-1][:40]}… {os.path.getsize(path)/1e6:.0f} MB em {time.time()-t:.1f}s")
    return h5py.File(path, "r")

def scaled(ds, sl):
    a = ds[sl]
    fill = ds.attrs.get("_FillValue")
    sf = float(np.ravel(ds.attrs.get("scale_factor", [1]))[0])
    ao = float(np.ravel(ds.attrs.get("add_offset", [0]))[0])
    out = a.astype(np.float32) * sf + ao
    if fill is not None:
        out[a == np.ravel(fill)[0]] = np.nan
    return out

def proj_params(f):
    g = f["goes_imager_projection"].attrs
    v = lambda k: float(np.ravel(g[k])[0])
    return {"req": v("semi_major_axis"), "rpol": v("semi_minor_axis"),
            "H": v("perspective_point_height") + v("semi_major_axis"),
            "lon0": math.radians(v("longitude_of_projection_origin"))}

def geos_xy(lat, lon, p):
    """lat/lon (graus) -> ângulos de varredura x, y (rad). NaN onde a Terra não é visível."""
    req, rpol, H, lon0 = p["req"], p["rpol"], p["H"], p["lon0"]
    e2 = 1 - rpol ** 2 / req ** 2
    phi = np.radians(lat); lam = np.radians(lon) - lon0
    phic = np.arctan(rpol ** 2 / req ** 2 * np.tan(phi))
    rc = rpol / np.sqrt(1 - e2 * np.cos(phic) ** 2)
    sx = H - rc * np.cos(phic) * np.cos(lam)
    sy = -rc * np.cos(phic) * np.sin(lam)
    sz = rc * np.sin(phic)
    vis = H * (H - sx) >= sy ** 2 + (req ** 2 / rpol ** 2) * sz ** 2
    x = np.arcsin(-sy / np.sqrt(sx ** 2 + sy ** 2 + sz ** 2))
    y = np.arctan(sz / sx)
    x[~vis] = np.nan; y[~vis] = np.nan
    return x, y

class Grid:
    """Pedaço recortado de um canal do GOES + amostrador bicúbico."""
    def __init__(self, f, p, w, e, s, n, pad=1.0, step=1, smooth=0.0, fill=0.0, var="CMI"):
        xs = f["x"]; ys = f["y"]
        sfx = float(np.ravel(xs.attrs["scale_factor"])[0]); ofx = float(np.ravel(xs.attrs["add_offset"])[0])
        sfy = float(np.ravel(ys.attrs["scale_factor"])[0]); ofy = float(np.ravel(ys.attrs["add_offset"])[0])
        nx, ny = xs.shape[0], ys.shape[0]
        lat = np.linspace(s - pad, n + pad, 80); lon = np.linspace(w - pad, e + pad, 80)
        LON, LAT = np.meshgrid(lon, lat); gx, gy = geos_xy(LAT, LON, p)
        c = (gx - ofx) / sfx; r = (gy - ofy) / sfy
        c0 = max(0, int(np.nanmin(c)) - 8); c1 = min(nx, int(np.nanmax(c)) + 9)
        r0 = max(0, int(np.nanmin(r)) - 8); r1 = min(ny, int(np.nanmax(r)) + 9)
        t = time.time()
        data = scaled(f[var], (slice(r0, r1), slice(c0, c1)))
        if step > 1:   # média em blocos (reduz o visível de 500 m para a imagem base)
            h, w_ = (data.shape[0] // step) * step, (data.shape[1] // step) * step
            data = np.nanmean(data[:h, :w_].reshape(h // step, step, w_ // step, step), axis=(1, 3))
        valid = np.isfinite(data)
        data = np.where(valid, data, fill).astype(np.float64)
        if smooth > 0:
            data = gaussian_filter(data, smooth)
        # V10: PIXEL REAL — sem spline/suavização, cada ponto pega o pixel do satélite mais próximo
        self.coef = data
        self.valid = valid.astype(np.float32)
        self.lo, self.hi = float(np.nanmin(data)), float(np.nanmax(data))
        self.sfx, self.ofx, self.sfy, self.ofy = sfx * step, ofx + sfx * (step - 1) / 2, sfy * step, ofy + sfy * (step - 1) / 2
        self.c0, self.r0, self.step = c0 / step, r0 / step, step
        print(f"  janela {r1-r0}x{c1-c0} px (passo {step}) lida em {time.time()-t:.1f}s")

    def sample(self, gx, gy, order=0):
        cc = (gx - self.ofx) / self.sfx - self.c0
        rr = (gy - self.ofy) / self.sfy - self.r0
        bad = ~np.isfinite(cc) | ~np.isfinite(rr)
        cc = np.where(bad, -10, cc); rr = np.where(bad, -10, rr)
        out = map_coordinates(self.coef, [rr, cc], order=order, prefilter=False, mode="nearest")
        ok = map_coordinates(self.valid, [rr, cc], order=0, mode="constant", cval=0.0) > 0.5
        out[bad | ~ok] = np.nan
        return out

# ---------------------------------------------------------------- desenho
STYLE = os.environ.get("SAT_STYLE", "v23")   # V2.36: v23 = nuvem fria colorida igual em todo lugar (no norte ficava cinza)   # V22: cores e contraste novos (ligado em 21/11; "v21" = antigo)
def vis_tone(rn, style):
    """Brilho do visível (0..1 -> 0..255). V22: mais contraste (mar e chão mais escuros, nuvem mais branca)."""
    if style == "v21":
        return 255.0 * np.clip(rn, 0, 1.0) ** 0.6
    x = np.clip((rn - 0.03) / 0.92, 0, 1) ** 0.45
    return 255.0 * (0.6 * x + 0.4 * smoothstep(x))
def cold_limit(lat, style, when=None):
    """V22: a partir de que temperatura a nuvem vira COLORIDA. Perto dos polos o próprio chão
    fica abaixo de -20 °C no inverno; lá só pinta de cor o que é bem mais frio que o chão."""
    if style in ("v21", "v23"):
        return np.full(lat.shape, -20.5)
    # só no hemisfério que está no inverno (chão gelado); no verão nuvem fria a -25 °C é nuvem mesmo
    m = (when or dt.datetime.utcnow()).month
    north_winter = m in (10, 11, 12, 1, 2, 3, 4)
    side = (lat > 0) if north_winter else (lat < 0)
    return -20.5 - 24.0 * smoothstep((np.abs(lat) - 38.0) / 18.0) * side
def draw(z, box, p, ir, vis, when, west=None, style=None):
    style = style or STYLE
    """Imagem RGBA Web Mercator (z, box). ir/vis = Grid (vis pode ser None à noite).
    west = (Grid do GOES-18, parâmetros) para a parte a oeste de WEST_CUT (V16)."""
    x0, y0, x1, y1 = box
    W, Hh = x1 - x0, y1 - y0; N = 256 * 2 ** z
    rgba = np.zeros((Hh, W, 4), np.float32)
    lon = (np.arange(x0, x1) + 0.5) / N * 360 - 180
    for r0 in range(0, Hh, 512):
        rows = np.arange(y0 + r0, min(y1, y0 + r0 + 512)) + 0.5
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * rows / N))))
        LON, LAT = np.meshgrid(lon, lat)
        gx, gy = geos_xy(LAT, LON, p)
        # V18: no norte (Canadá) cada pixel do GOES fica enorme e esticado; o "pixel mais próximo"
        # vira escadinha. Lá a temperatura é interpolada (bilinear) — as cores continuam as da paleta.
        # V2.38: pixel real do satélite em TODO lugar, sem misturar nada (igual ao Prev Master):
        # cada ponto da imagem pega a temperatura do pixel do GOES que está embaixo dele.
        def samp(g, x, y):
            return g.sample(x, y) - 273.15
        tc = samp(ir, gx, gy)
        use18 = np.zeros(tc.shape, bool)
        if west is not None and LON.min() < WEST_CUT + BLEND:
            g18, p18 = west
            hx, hy = geos_xy(LAT, LON, p18)
            t18 = samp(g18, hx, hy)
            # V18: emenda suave GOES-18 / GOES-19 (antes era um corte reto e aparecia uma "parede")
            w18 = smoothstep((WEST_CUT + BLEND - LON) / (2 * BLEND))
            f18, f19 = np.isfinite(t18), np.isfinite(tc)
            tc = np.where(f18 & f19, w18 * t18 + (1 - w18) * tc, np.where(f18, t18, tc))
            use18 = f18 & ((w18 > 0.5) | ~f19)
        okir = np.isfinite(tc); tc = np.nan_to_num(tc, nan=40.0)
        rgb_ir = ir_colors(tc)
        lim = cold_limit(LAT, style, when)
        # Cores SEMPRE da paleta Weathernerds, nunca misturadas:
        #  - topos frios (-20 °C ou menos, parte colorida da paleta): cor exata e 100% opaca;
        #  - parte cinza da paleta (nuvem morna): transparência gradual até sumir no chão quente.
        colored = tc <= lim
        if style != "v21":   # V22: chão gelado (entre -20 e o limite) fica cinza claro, não azul de tempestade
            gl = np.clip(191.0 + (-20.5 - tc) * 1.6, 0, 238.0)
            cold_ground = (tc <= -20.5) & ~colored
            rgb_ir = np.where(cold_ground[..., None], gl[..., None].repeat(3, -1), rgb_ir)
        # chão/céu limpo (+15 °C ou mais) some; nuvem a partir de +5 °C já fica opaca (cinza firme, sem desbotar)
        a_ir = np.where(colored, 1.0, smoothstep((15.0 - tc) / 10.0))
        rgb, a = rgb_ir, a_ir
        if vis is not None:
            # De dia o visível só entra na parte CINZA (dá a textura fina de 500 m das nuvens
            # baixas); a parte colorida continua sendo a cor exata do infravermelho.
            cz = cos_zenith(LAT, LON, when)
            day = smoothstep((cz - 0.03) / 0.17)
            if np.any(day > 0):
                rf = vis.sample(gx, gy)
                okv = np.isfinite(rf) & (day > 0.5) & ~colored & (~use18 if style == "v21" else True)   # V22: o visível do GOES-19 também no oeste
                rn = np.nan_to_num(rf, nan=0.0) / np.clip(cz, 0.15, 1.0)
                gray = vis_tone(rn, style)
                a_vis = smoothstep((rn - 0.12) / 0.20)
                a_vis *= 1.0 - smoothstep((tc - 22.0) / 10.0) * (rn < 0.55)   # salares/areia quentes não são nuvem
                rgb = np.where(okv[..., None], gray[..., None].repeat(3, -1), rgb_ir)
                a = np.where(okv, np.maximum(a_vis, a_ir * 0.6), a_ir)
        # V6: fundo OPACO de novo (chão e céu limpo aparecem como no satélite, sem ver o mapa por baixo)
        a = np.where(okir, 1.0, 0.0)
        rgba[r0:r0 + len(rows), :, :3] = rgb
        rgba[r0:r0 + len(rows), :, 3] = a * 255.0
    return Image.fromarray(np.clip(rgba + 0.5, 0, 255).astype(np.uint8), "RGBA")

def webp(img, q, lossless=True):
    """Base (2 km): WebP SEM perda, para as cores da paleta saírem exatas.
    Detalhe (500 m): com perda em qualidade alta — cada cor ocupa vários pixels, então quase não
    muda, e o arquivo fica ~4x menor (carrega bem mais rápido no site)."""
    if not lossless:
        b = io.BytesIO(); img.save(b, "WEBP", quality=q, alpha_quality=100, method=4); return b.getvalue()
    b = io.BytesIO(); img.save(b, "WEBP", lossless=True, quality=60, method=3, exact=True)
    if b.tell() < 22e6:
        return b.getvalue()
    print("  lossless grande demais (%.1f MB); usando qualidade 95" % (b.tell() / 1e6))
    b = io.BytesIO(); img.save(b, "WEBP", quality=95, alpha_quality=100, method=4); return b.getvalue()

CHUNK = 512   # V9: a imagem é cortada em pedaços de 512 px; o site baixa só os pedaços que aparecem na tela

def make_pack(img, q, lossless=True, with_lite=False):
    """Pacote de um quadro: [SWPK][tamanho do cabeçalho][cabeçalho JSON][imagem leve][pedaços].
    O site lê o cabeçalho, mostra a imagem leve (bem pixelada) na hora e depois baixa,
    com 'pedidos parciais', só os pedaços de alta qualidade da parte que a pessoa está vendo."""
    W, H = img.size
    cols, rows = math.ceil(W / CHUNK), math.ceil(H / CHUNK)
    blobs, chunks, off = [], [], 0
    lite = None
    if with_lite:
        li = img.resize((max(1, W // 4), max(1, H // 4)), Image.NEAREST)  # 1/4 do tamanho, cores exatas
        lb = webp(li, max(q, 88), lossless=lossless)   # V3.10: a leve tb fica com perda leve quando o pacote é com perda
        lite = [off, len(lb), li.size[0], li.size[1]]; blobs.append(lb); off += len(lb)
    for r in range(rows):
        for c in range(cols):
            box = (c * CHUNK, r * CHUNK, min(W, (c + 1) * CHUNK), min(H, (r + 1) * CHUNK))
            part = img.crop(box)
            if part.getextrema()[3][1] == 0:      # pedaço todo transparente: não precisa baixar
                chunks.append(None); continue
            b = webp(part, q, lossless=lossless)
            chunks.append([off, len(b)]); blobs.append(b); off += len(b)
    head = json.dumps({"w": W, "h": H, "cs": CHUNK, "cols": cols, "rows": rows, "lite": lite, "chunks": chunks},
                      separators=(",", ":")).encode()
    return b"SWPK" + len(head).to_bytes(4, "little") + head + b"".join(blobs)

# ---------------------------------------------------------------- V2.39: DADO BRUTO (pixel real desenhado pelo site)
# O site recebe a temperatura de cada pixel do GOES-19 (grade original dele) e desenha cada pixel com o
# formato real (quadrilátero inclinado, bordas retas) em qualquer zoom — igual ao Prev Master.
# 1 byte por pixel: 0 = sem dado; 1..195 = 163–260 K de 0,5 em 0,5; 196..255 = 261–320 K de 1 em 1.
RAW_W = WEST_CUT - BLEND - 1.0           # a oeste disso o site usa a imagem base (GOES-18)
RAW_SPLIT, RAW_COLD0 = 260.0, 163.0
def raw_encode(tk):
    q = np.zeros(tk.shape, np.uint8)
    ok = np.isfinite(tk)
    cold = ok & (tk < RAW_SPLIT); warm = ok & ~cold
    q[cold] = np.clip(np.round((tk[cold] - RAW_COLD0) / 0.5) + 1, 1, 195).astype(np.uint8)
    q[warm] = np.clip(np.round(tk[warm] - RAW_SPLIT) + 196, 196, 255).astype(np.uint8)
    return q
def raw_decode_k(code):
    code = np.asarray(code, np.float64)
    return np.where(code <= 195, RAW_COLD0 + (code - 1) * 0.5, RAW_SPLIT + (code - 196))
def raw_lut():
    """256 cores (RGB) — a paleta do site é a mesma do robô."""
    codes = np.arange(256); tc = raw_decode_k(codes) - 273.15
    rgb = ir_colors(tc).astype(np.uint8); rgb[0] = 0
    return rgb.tobytes()
def make_raw(f, p):
    import base64
    g = Grid(f, p, RAW_W, EAST, SOUTH, NORTH, pad=0.5, smooth=0.0, fill=np.nan)
    tk = np.where(g.valid > 0.5, g.coef, np.nan)
    q = raw_encode(tk); H, W = q.shape
    cols, rows = math.ceil(W / CHUNK), math.ceil(H / CHUNK)
    blobs, chunks, off = [], [], 0
    for r in range(rows):
        for c in range(cols):
            part = q[r * CHUNK:(r + 1) * CHUNK, c * CHUNK:(c + 1) * CHUNK]
            if not part.any():
                chunks.append(None); continue
            b = io.BytesIO(); Image.fromarray(part, "L").save(b, "PNG", optimize=False, compress_level=7)
            bb = b.getvalue(); chunks.append([off, len(bb)]); blobs.append(bb); off += len(bb)
    geo = {"req": p["req"], "rpol": p["rpol"], "H": p["H"], "lon0": p["lon0"],
           "ofx": g.ofx, "sfx": g.sfx, "ofy": g.ofy, "sfy": g.sfy, "c0": g.c0, "r0": g.r0}
    head = json.dumps({"w": W, "h": H, "cs": CHUNK, "cols": cols, "rows": rows, "lite": None, "chunks": chunks,
                       "raw": 1, "geo": geo, "cut": RAW_W, "lut": base64.b64encode(raw_lut()).decode()},
                      separators=(",", ":")).encode()
    return b"SWPK" + len(head).to_bytes(4, "little") + head + b"".join(blobs), (W, H)

# ---------------------------------------------------------------- principal
def is_daylight(when):
    lat, lon = np.meshgrid(np.linspace(SOUTH, NORTH, 30), np.linspace(WEST, EAST, 30))
    return bool(np.any(cos_zenith(lat, lon, when) > 0.02))

def process(ir_key, vis_key, stamp, when, ir18_key=None, only_lq=False):
    """only_lq: V3.11 — refaz só as imagens com perda leve (base e Alasca) de um quadro antigo; o dado bruto já está certo."""
    print("Refazendo (com perda leve)" if only_lq else "Processando", stamp, "(dia)" if vis_key else "(noite)", "+ GOES-18" if ir18_key else "")
    west = None; ak = None
    if ir18_key:
        try:
            f18 = open_remote(ir18_key, "/tmp/c13_18.nc"); p18 = proj_params(f18)
            west = (Grid(f18, p18, WEST, WEST_CUT + BLEND + 2, SOUTH, NORTH, smooth=0.0, fill=300.0), p18)
            try:
                ak = (Grid(f18, p18, AK_W, AK_E + 1, AK_S, AK_N, smooth=0.0, fill=300.0), p18)
            except Exception as e:
                print("  Alasca falhou:", e)
            f18.close(); os.remove("/tmp/c13_18.nc")
        except Exception as e:
            print("  GOES-18 falhou, usando só o GOES-19:", e); west = None
    fi = open_remote(ir_key, "/tmp/c13.nc"); p = proj_params(fi)
    ir_base = Grid(fi, p, WEST, EAST, SOUTH, NORTH, smooth=0.0, fill=300.0)
    raw_data = None
    try:
        if only_lq:
            raise LookupError("pula")
        t = time.time(); raw_data, raw_size = make_raw(fi, p)
        print(f"  dado bruto: {raw_size[0]}x{raw_size[1]} px, pacote {len(raw_data)/1e6:.1f} MB, {time.time()-t:.1f}s")
        if len(raw_data) > 24e6:
            print("  dado bruto grande demais; fica sem"); raw_data = None
    except LookupError:
        raw_data = None
    except Exception as e:
        print("  dado bruto falhou:", e); raw_data = None
    ir_det = None
    fi.close()
    vis_base = vis_det = None
    if vis_key:
        try:
            fv = open_remote(vis_key, "/tmp/c02.nc")
            vis_base = Grid(fv, p, WEST, EAST, SOUTH, NORTH, step=4, fill=0.0)    # 500 m -> 2 km (média)
            vis_det = Grid(fv, p, D_WEST, D_EAST, D_SOUTH, D_NORTH, step=1, fill=0.0)  # 500 m nativo
            fv.close(); os.remove("/tmp/c02.nc")
        except Exception as e:
            print("  visível falhou, usando só infravermelho:", e)
    out = {}
    if raw_data is not None:   # V2.39: o dado bruto substitui o detalhe z8 (mesmo número de gravações no KV)
        kv_put(f"frame-{stamp}-z9-raw{VERSION}.pack", raw_data, "application/octet-stream", TTL)
        out["raw"] = True
    for z, (w, e, s, n), irg, visg, q in ((BASE_Z, (WEST, EAST, SOUTH, NORTH), ir_base, vis_base, 84),):
        t = time.time(); box = pixel_box(z, w, e, s, n)
        im = draw(z, box, p, irg, visg, when, west if z == BASE_Z else None)
        data = make_pack(im, LOSSY_Q, lossless=False, with_lite=(z == BASE_Z))   # V3.10: com perda leve (bem menor, quase igual) — antes sem perda
        if len(data) > 23e6:
            print("  pacote sem perda grande demais; usando qualidade 95 no detalhe")
            data = make_pack(im, 95, lossless=False, with_lite=(z == BASE_Z))   # V15: base das Américas pode ficar grande
        if len(data) > 23e6 and z == DETAIL_Z:
            data = make_pack(im, 85, lossless=False)   # V2.36: detalhe z7 grande — qualidade 85 ainda fica nítido
        print(f"  z{z}: {im.size[0]}x{im.size[1]} px, pacote {len(data)/1e6:.1f} MB, {time.time()-t:.1f}s")
        if len(data) > 24e6:
            if z == DETAIL_Z:   # não perde o quadro inteiro por causa do detalhe: fica só a base
                print("  detalhe grande demais; quadro sem detalhe"); out[z] = box_bounds(z, box); out["nodetail"] = True; continue
            raise RuntimeError("Imagem grande demais para o KV.")
        kv_put(f"frame-{stamp}-z{z}-{VERSION}.pack", data, "application/octet-stream", LONG_TTL if (z == BASE_Z and keeper(stamp)) else TTL)
        out[z] = box_bounds(z, box)
    if ak is not None:   # V19: Alasca
        try:
            t = time.time(); box = pixel_box(BASE_Z, AK_W, AK_E, AK_S, AK_N)
            im = draw(BASE_Z, box, ak[1], ak[0], None, when, None)
            data = make_pack(im, LOSSY_Q, lossless=False, with_lite=True)   # V3.10: com perda leve
            kv_put(f"frame-{stamp}-z{BASE_Z}-ak{VERSION}.pack", data, "application/octet-stream", TTL)
            out["ak"] = True
            print(f"  Alasca: {im.size[0]}x{im.size[1]} px, pacote {len(data)/1e6:.1f} MB, {time.time()-t:.1f}s")
        except Exception as e:
            print("  Alasca falhou:", e)
    return out

def save_index(frames, bounds):
    frames = sorted({fr["stamp"]: fr for fr in frames}.values(), key=lambda fr: fr["time"])
    recent = frames[-KEEP_FRAMES:]
    if recent:
        # V21: além das últimas 3 h (de 10 em 10 min), 1 quadro por hora até 12 h atrás, só a imagem base
        lim = recent[0]["time"]; old_lim = recent[-1]["time"] - LONG_HOURS * 3600 * 1000
        older = [dict(fr, detail=False, ak=False, raw=False) for fr in frames[:-KEEP_FRAMES] if fr.get("long") and fr["time"] >= old_lim and fr["time"] < lim]
        frames = older + recent
    index = {"updated": int(time.time() * 1000), "band": "C13+C02", "ver": VERSION, "satellite": "GOES-19",
             "zooms": [BASE_Z], "bounds": {f"z{BASE_Z}": bounds[BASE_Z]}, "pack": True,
             "raw": {"enc": 1, "cut": RAW_W, "bounds": [SOUTH, RAW_W, NORTH, EAST]},
             "ak": {"z": BASE_Z, "bounds": box_bounds(BASE_Z, pixel_box(BASE_Z, AK_W, AK_E, AK_S, AK_N))}, "frames": frames}
    kv_put("index.json", json.dumps(index), "application/json")
    return frames

def main():
    ir_keys = list_keys(IR_BAND)[:KEEP_FRAMES]
    if not ir_keys:
        raise SystemExit("Nenhum arquivo GOES-19 encontrado nas últimas horas.")
    index = kv_get_json("index.json") or {"frames": []}
    if index.get("ver") != VERSION:
        index = {"frames": []}  # mudou o desenho: começa uma animação nova
    vis_by_start = {}
    try:
        for k in (list_keys(VIS_BAND) if DAY_VIS else []):
            vis_by_start[scan_start(k)[:11]] = k   # V20: casa pelo MINUTO (o visível às vezes começa 1 s antes/depois)
    except Exception as e:
        print("Lista do visível falhou:", e)
    # V20: quadros de DIA que ficaram sem o visível (bug do segundo) são refeitos, senão o fundo pisca na animação
    redo = set()
    for fr in index["frames"]:
        if DAY_VIS and not fr.get("day") and is_daylight(dt.datetime.fromtimestamp(fr["time"] / 1000, dt.timezone.utc).replace(tzinfo=None)):
            k = next((ik for ik in ir_keys if stamp_of(ik)[0] == fr["stamp"]), None)
            if k and scan_start(k)[:11] in vis_by_start:
                redo.add(fr["stamp"])
    if redo:
        print("Refazendo", len(redo), "quadro(s) de dia que ficaram sem o visível")
    # V3.11: quadros antigos sem perda (pesados) são regravados por cima com perda leve, nas mesmas chaves
    # (a versão nova substitui a velha no KV; o índice não muda, a animação não some no meio)
    old_by_stamp = {fr["stamp"]: fr for fr in index["frames"]}
    lq_redo = {st for st, fr in old_by_stamp.items() if not fr.get("lq") and st not in redo}
    have = set(old_by_stamp) - redo - lq_redo
    todo = [(k, *stamp_of(k)) for k in ir_keys]
    todo = [t for t in todo if t[1] not in have]
    if lq_redo - {t[1] for t in todo}:
        try:   # quadros de hora cheia (até 12 h atrás) estão fora da lista curta
            for k in list_keys(IR_BAND, hours=LONG_HOURS + 2):
                if stamp_of(k)[0] in lq_redo and all(t[1] != stamp_of(k)[0] for t in todo):
                    todo.append((k, *stamp_of(k)))
        except Exception as e:
            print("Lista longa falhou:", e)
    new_first = [t for t in todo if t[1] not in lq_redo]
    todo = (new_first + [t for t in todo if t[1] in lq_redo])[:MAX_PER_RUN]
    if lq_redo:
        print(f"{len(lq_redo)} quadro(s) antigo(s) sem perda para regravar com perda leve")
    long_lists = {}
    def long_list(band, sat="G19"):   # lista de 14 h, só se precisar (quadros de hora cheia antigos)
        if (band, sat) not in long_lists:
            try:
                long_lists[(band, sat)] = {scan_start(k): k for k in list_keys(band, hours=LONG_HOURS + 2, sat=sat)}
            except Exception as e:
                print("Lista longa falhou:", e); long_lists[(band, sat)] = {}
        return long_lists[(band, sat)]
    if not todo:
        print("Todos os quadros já estão no site. Nada a fazer."); return
    g18_by_start = {}
    try:
        for k in list_keys(IR_BAND, sat="G18"):
            g18_by_start[scan_start(k)] = k
    except Exception as e:
        print("Lista do GOES-18 falhou:", e)
    print(f"Faltam {len(todo)} quadro(s); fazendo do mais novo pro mais velho.")
    frames = [fr for fr in index["frames"] if fr["stamp"] not in redo]; bounds = None; saved = False
    lq_done = 0
    for i, (key, stamp, ms, when) in enumerate(todo):
        vis_key = vis_by_start.get(scan_start(key)[:11]) if (DAY_VIS and is_daylight(when)) else None
        try:
            st = scan_start(key)
            k18 = g18_by_start.get(st) or next((v for s_, v in g18_by_start.items() if s_[:11] == st[:11]), None)   # mesmo minuto
            if stamp in lq_redo:
                old = old_by_stamp[stamp]
                if old.get("day") and not vis_key:
                    vis_key = next((v for s_, v in long_list(VIS_BAND).items() if s_[:11] == st[:11]), None)
                vis_key = vis_key if old.get("day") else None   # mantém o mesmo fundo (dia/noite) do quadro antigo
                if not k18:
                    k18 = next((v for s_, v in long_list(IR_BAND, "G18").items() if s_[:11] == st[:11]), None)
                if old.get("day") and not vis_key:
                    print("  sem o visível desse horário; mantém o quadro antigo")
                    for fr in frames:
                        if fr["stamp"] == stamp:
                            fr["lq"] = "velho"   # não tenta de novo
                    saved = False; bounds = bounds or {BASE_Z: index["bounds"][f"z{BASE_Z}"]}; continue
                b2 = process(key, vis_key, stamp, when, k18, only_lq=True)
                bounds = bounds or b2
                for fr in frames:
                    if fr["stamp"] == stamp:
                        fr["lq"] = True
                        if old.get("ak") and not b2.get("ak"):
                            fr["ak"] = False
                lq_done += 1; saved = False; continue
            bounds = process(key, vis_key, stamp, when, k18)
        except Exception as e:
            print("  falhou:", e); continue
        frames.append({"stamp": stamp, "time": ms, "detail": False, "raw": bool(bounds.get("raw")), "day": bool(vis_key), "pack": True, "ak": bool(bounds.get("ak")), "long": keeper(stamp), "lq": True})
        saved = False
        if i % 3 == 2:   # salva o progresso de vez em quando (cada gravação conta no limite do KV)
            frames = save_index(frames, bounds); saved = True
    if bounds and not saved:
        frames = save_index(frames, bounds)
    if not frames:
        raise RuntimeError("Nenhum quadro do satélite pôde ser processado.")
    print("Pronto:", len(frames), "quadros no site (", frames[0]["stamp"], "→", frames[-1]["stamp"], ")")


# ---------------------------------------------------------------- V3.25: SATÉLITE "T2" (pirâmide de quadradinhos)
# Cada quadro vira UM pacote com quadradinhos de 256 px (z2 até z6) com o CÓDIGO da temperatura
# (1 byte por pixel, o mesmo do dado bruto). O site pinta com a paleta (cores sempre certas em qualquer
# zoom) e, quando aproxima mais que z6, aumenta o pixel sem borrar (pixel grande de verdade).
# Fica 24 h de quadros de 10 em 10 min. Só baixa os quadradinhos que aparecem na tela.
T2_ON = os.environ.get("SAT_T2", "0") == "1"
COR_ON = os.environ.get("SAT_COR", "0") == "1"
CEL_ON = os.environ.get("SAT_CEL", "1") == "1"   # V3.54: células de tempestade (robo/celulas.py), vão dentro do index.json
CEL = None
_CEL_PREV = None

def cel_update(key, ms):
    """Acha as células no quadro mais novo (topo frio + raios + movimento) e guarda pra ir no índice."""
    global CEL, _CEL_PREV
    import celulas as C
    t = time.time()
    tk = C.tk_grid(key)
    prev = _CEL_PREV[1] if _CEL_PREV and 5 * 60000 <= ms - _CEL_PREV[0] <= 25 * 60000 else None
    dtm = (ms - _CEL_PREV[0]) / 60000 if prev is not None else 10
    if prev is None:   # pega o quadro 10 min antes
        when = dt.datetime.utcfromtimestamp(ms / 1000) - dt.timedelta(minutes=10)
        ks = [k for k in list_keys_hour(IR_BAND, when) if stamp_of(k)[2].minute == when.minute]
        if ks:
            prev = C.tk_grid(ks[0]); dtm = 10
    if sum(len(v) for v in _glm_cache.values()) < 500:   # V3.64: robô acabou de começar: busca os raios antes (sem raio as células saem erradas)
        try:
            glm_update(write=False)
        except Exception as e:
            print("  células: raios falharam:", e)
    pts = [p for k in sorted(_glm_cache) for p in _glm_cache[k]]
    if not pts:
        print("  células: sem raios ainda, pulando"); return
    a = np.array([(la, lo, tt) for la, lo, tt in pts], np.float64).reshape(-1, 3)
    f10 = a[(a[:, 2] >= ms - 5 * 60000) & (a[:, 2] < ms + 5 * 60000)][:, :2] if len(a) else a[:, :2]
    f30 = a[(a[:, 2] >= ms - 25 * 60000) & (a[:, 2] < ms - 5 * 60000)][:, :2] if len(a) else a[:, :2]
    res = C.analyse(tk, prev, dtm, f10, f30)[:220]
    # V3.55: rastro — liga cada célula com a mais perto do quadro anterior (até 6 posições = ~1 h)
    if CEL and 5 * 60000 <= ms - CEL["t"] <= 25 * 60000:
        for c in res:
            best = None
            for q in CEL["c"]:
                dy = (c["c"][0] - q["c"][0]) * 111.2; dx = (c["c"][1] - q["c"][1]) * 111.2 * math.cos(math.radians(c["c"][0]))
                d = math.hypot(dx, dy)
                if d < 30 and (best is None or d < best[0]):
                    best = (d, q)
            if best:
                c["tr"] = (best[1].get("tr", []) + [best[1]["c"]])[-6:]
    _CEL_PREV = (ms, tk)
    CEL = {"v": C.CEL_VER, "t": ms, "lead": C.LEAD_MIN, "glm": int(len(f10)), "c": res}
    print(f"  células: {len(res)} (raios {len(f10)}/{len(f30)}) em {time.time()-t:.0f}s")
    try:
        cel_publish(CEL)
    except Exception as e:
        print("  células: publicar no GitHub falhou:", e)

_CEL_SHA = None
def cel_publish(obj):
    """V3.57: as células vão pro GitHub (ramo 'dados', arquivo cel.json) — não gasta gravação do Cloudflare."""
    global _CEL_SHA
    import base64
    tok, repo = os.environ.get("GH_TOKEN"), os.environ.get("GH_REPO")
    if not tok or not repo:
        return
    h = {"Authorization": "Bearer " + tok, "Accept": "application/vnd.github+json"}
    url = f"https://api.github.com/repos/{repo}/contents/cel.json"
    if _CEL_SHA is None:
        r = requests.get(url, headers=h, params={"ref": "dados"}, timeout=30)
        _CEL_SHA = r.json().get("sha") if r.ok else ""
    body = {"message": "células " + str(obj["t"]), "branch": "dados",
            "content": base64.b64encode(json.dumps(obj, separators=(",", ":")).encode()).decode()}
    if _CEL_SHA:
        body["sha"] = _CEL_SHA
    r = requests.put(url, headers=h, json=body, timeout=30)
    if r.status_code == 409 or r.status_code == 422:   # sha velho: pega de novo e tenta 1 vez
        g = requests.get(url, headers=h, params={"ref": "dados"}, timeout=30)
        body["sha"] = g.json().get("sha") if g.ok else None
        r = requests.put(url, headers=h, json=body, timeout=30)
    r.raise_for_status()
    _CEL_SHA = r.json()["content"]["sha"]
    print("  células publicadas no GitHub")   # V3.47: cor natural (robo/cor.py), feita antes de cada rodada do T2
T2_VER = "t2b"
T2_ZMIN, T2_ZMAX = 2, 6
T2_Q = int(os.environ.get("SAT_T2_Q", "88"))   # V3.75: 75 deixava cortes e "manchas" de compressão nas nuvens
T2_HOURS = 24
T2_TTL = (T2_HOURS + 2) * 3600
T2_MAX_FRAMES = T2_HOURS * 6 + 1
# V3.48: período longo (até 100 h): 1 quadro por hora, z2–z5, guardado à parte (t2-<quadro>-t2bl.pack)
T2L_VER = "t2bl"
T2L_HOURS = int(os.environ.get("SAT_T2_LONG_H", "100"))
T2L_ZMAX = 5
T2L_TTL = (T2L_HOURS + 2) * 3600
LONG = None
RAW_TTL = 70 * 60                       # o dado bruto (vista 3D) só dos quadros mais novos
T2_MOS_W, T2_MOS_H = 8192, 12288         # mosaico z6 alinhado aos quadradinhos z2 (0..1 x 0..2): cobre -180..0 / 85..-85
T2_Z6_SOUTH_OF = float(os.environ.get("SAT_T2_Z6_N", "50"))   # z6 só ao sul dessa latitude (economia de espaço)
DECODE_K = np.where(np.arange(256) == 0, np.nan, raw_decode_k(np.arange(256))).astype(np.float32)

def temp_k(z, box, p, ir, west=None):
    """Temperatura (K) Web Mercator do retângulo box no zoom z; NaN = sem dado. Igual ao draw()."""
    x0, y0, x1, y1 = box
    W, Hh = x1 - x0, y1 - y0; N = 256 * 2 ** z
    out = np.full((Hh, W), np.nan, np.float32)
    lon = (np.arange(x0, x1) + 0.5) / N * 360 - 180
    for r0 in range(0, Hh, 512):
        rows = np.arange(y0 + r0, min(y1, y0 + r0 + 512)) + 0.5
        lat = np.degrees(np.arctan(np.sinh(np.pi * (1 - 2 * rows / N))))
        LON, LAT = np.meshgrid(lon, lat)
        gx, gy = geos_xy(LAT, LON, p)
        tc = ir.sample(gx, gy)
        if west is not None and LON.min() < WEST_CUT + BLEND:
            g18, p18 = west
            hx, hy = geos_xy(LAT, LON, p18)
            t18 = g18.sample(hx, hy)
            w18 = smoothstep((WEST_CUT + BLEND - LON) / (2 * BLEND))
            f18, f19 = np.isfinite(t18), np.isfinite(tc)
            tc = np.where(f18 & f19, w18 * t18 + (1 - w18) * tc, np.where(f18, t18, tc))
        out[r0:r0 + len(rows)] = tc
    return out

def t2_down(codes):
    """Zoom de baixo: média das temperaturas de 2x2 pixels (ignora os sem dado)."""
    k = DECODE_K[codes]
    h, w = k.shape
    k = k.reshape(h // 2, 2, w // 2, 2)
    ok = np.isfinite(k)
    s = np.where(ok, k, 0).sum(axis=(1, 3)); n = ok.sum(axis=(1, 3))
    m = np.where(n > 0, s / np.maximum(n, 1), np.nan)
    return raw_encode(m)

T2_FMT = os.environ.get("SAT_T2_FMT", "avif")
# V3.81: codificação "fine" = 0,5 °C por degrau também na nuvem baixa/mar (antes 1 °C acima de -13 °C: textura sumia)
T2_ENC = os.environ.get("SAT_T2_ENC", "old")
FINE_A, FINE_B, FINE_C = 175.0, 215.0, 319.5     # 175-215 K a 1 K (códigos 1-40), 215-319,5 K a 0,5 K (41-250)
def fine_encode(tk):
    tk = np.asarray(tk, np.float64); ok = np.isfinite(tk); q = np.zeros(tk.shape, np.uint8)
    t = np.where(ok, tk, 250.0)
    lo = np.clip(np.round(t - FINE_A) + 1, 1, 40)
    hi = np.clip(np.round((t - FINE_B) / 0.5) + 41, 41, 250)
    q[ok] = np.where(t[ok] < FINE_B, lo[ok], hi[ok]).astype(np.uint8)
    return q
def fine_decode_k(code):
    code = np.asarray(code, np.float64)
    return np.where(code <= 40, FINE_A + (code - 1), FINE_B + (np.minimum(code, 250) - 41) * 0.5)
def t2_encode(tk):
    return fine_encode(tk) if T2_ENC == "fine" else raw_encode(tk)
def t2_decode_table():
    c = np.arange(256)
    return np.where(c == 0, np.nan, fine_decode_k(c) if T2_ENC == "fine" else raw_decode_k(c)).astype(np.float32)
def t2_lut_bytes():
    if T2_ENC != "fine":
        return raw_lut()
    tc = fine_decode_k(np.arange(256)) - 273.15
    rgb = ir_colors(tc).astype(np.uint8); rgb[0] = 0
    return rgb.tobytes()
def t2_tile_bytes(a):
    b = io.BytesIO()
    if T2_FMT == "png":
        Image.fromarray(a, "L").save(b, "PNG", compress_level=9)
    elif T2_FMT == "webpll":
        Image.fromarray(a, "L").save(b, "WEBP", lossless=True, quality=100, method=int(os.environ.get("SAT_T2_WM", "4")))
    elif T2_FMT == "avif":
        Image.fromarray(a, "L").save(b, "AVIF", quality=T2_Q, speed=int(os.environ.get("SAT_T2_SPEED", "5")))
    else:
        Image.fromarray(a, "L").save(b, "WEBP", quality=T2_Q, method=4)
    return b.getvalue()

def make_t2(p, ir_base, west, ak, zmax=None):
    """Pacote T2: [SWT2][tamanho do cabeçalho][cabeçalho JSON {"t":{"z/x/y":[início,tamanho]}}][quadradinhos WebP].
    V3.26: cada zoom é desenhado direto do GOES (pixel mais perto), sem tirar média — nuvem nítida e cor certa."""
    t = time.time()
    tiles, blobs, off = {}, [], 0
    y_cut = None
    if T2_Z6_SOUTH_OF < 89:
        N = 256 * 2 ** T2_ZMAX
        y_cut = int((1 - merc_y(T2_Z6_SOUTH_OF) / math.pi) / 2 * N) // 256
    sizes = {}
    for z in range(zmax or T2_ZMAX, T2_ZMIN - 1, -1):
        sh = T2_ZMAX - z
        cur = np.zeros((T2_MOS_H >> sh, T2_MOS_W >> sh), np.uint8)
        def put(box, k):
            x0, y0, x1, y1 = box
            q = t2_encode(k)
            sub = cur[y0:y1, x0:x1]
            np.copyto(sub, q, where=(sub == 0) & (q > 0))
        box = pixel_box(z, WEST, EAST, SOUTH, NORTH)
        put(box, temp_k(z, box, p, ir_base, west))
        if ak is not None:
            try:
                box = pixel_box(z, AK_W, AK_E, AK_S, AK_N)
                put(box, temp_k(z, box, ak[1], ak[0], None))
            except Exception as e:
                print("  Alasca (t2) falhou:", e)
        H, W = cur.shape
        for ty in range(H // 256):
            if z == T2_ZMAX and y_cut is not None and ty < y_cut:
                continue
            for tx in range(W // 256):
                a = cur[ty * 256:(ty + 1) * 256, tx * 256:(tx + 1) * 256]
                if not a.any():
                    continue
                b = t2_tile_bytes(a)
                tiles[f"{z}/{tx}/{ty}"] = [off, len(b)]; blobs.append(b); off += len(b)
                sizes[z] = sizes.get(z, 0) + len(b)
        del cur
    head = json.dumps({"v": T2_VER, "zmin": T2_ZMIN, "zmax": zmax or T2_ZMAX, "t": tiles}, separators=(",", ":")).encode()
    data = b"SWT2" + len(head).to_bytes(4, "little") + head + b"".join(blobs)
    print(f"  T2: {len(tiles)} quadradinhos, {len(data)/1e6:.2f} MB (" + ", ".join(f"z{z} {s/1e6:.2f}" for z, s in sorted(sizes.items())) +
          f"), total {time.time()-t:.1f}s")
    return data

def pack_upto(data, zmax):
    """Mesmo pacote, só com os zooms até zmax (para o período longo)."""
    hn = int.from_bytes(data[4:8], "little"); head = json.loads(data[8:8 + hn]); base = 8 + hn
    tiles, blobs, off = {}, [], 0
    for k, (o, n) in head["t"].items():
        if int(k.split("/")[0]) <= zmax:
            blobs.append(data[base + o:base + o + n]); tiles[k] = [off, n]; off += n
    h = json.dumps({"v": T2L_VER, "zmin": T2_ZMIN, "zmax": zmax, "t": tiles}, separators=(",", ":")).encode()
    return b"SWT2" + len(h).to_bytes(4, "little") + h + b"".join(blobs)

def long_add(stamp, ms, data):
    kv_put(f"t2-{stamp}-{T2L_VER}.pack", pack_upto(data, T2L_ZMAX), "application/octet-stream", T2L_TTL)
    LONG.append({"stamp": stamp, "time": ms})

def long_prune():
    global LONG
    lim = (time.time() - T2L_HOURS * 3600 - 3600) * 1000   # V3.53: margem de 1 h (antes o mais velho era apagado e refeito sem parar)
    LONG = sorted({f["stamp"]: f for f in LONG if f["time"] >= lim}.values(), key=lambda f: f["time"])

def t2_lut_b64():
    import base64
    return base64.b64encode(t2_lut_bytes()).decode()

def process_t2(ir_key, stamp, when, ir18_key=None, with_raw=False, dry=False, zmax=None):
    print("Processando", stamp, "+ GOES-18" if ir18_key else "", "+ bruto" if with_raw else "")
    west = None; ak = None
    if ir18_key:
        try:
            f18 = open_remote(ir18_key, "/tmp/c13_18.nc"); p18 = proj_params(f18)
            west = (Grid(f18, p18, WEST, WEST_CUT + BLEND + 2, SOUTH, NORTH, smooth=0.0, fill=300.0), p18)
            try:
                ak = (Grid(f18, p18, AK_W, AK_E + 1, AK_S, AK_N, smooth=0.0, fill=300.0), p18)
            except Exception as e:
                print("  Alasca falhou:", e)
            f18.close(); os.remove("/tmp/c13_18.nc")
        except Exception as e:
            print("  GOES-18 falhou, usando só o GOES-19:", e); west = None
    fi = open_remote(ir_key, "/tmp/c13.nc"); p = proj_params(fi)
    ir_base = Grid(fi, p, WEST, EAST, SOUTH, NORTH, smooth=0.0, fill=300.0)
    out = {"t2": True}
    if with_raw:
        try:
            t = time.time(); raw_data, raw_size = make_raw(fi, p)
            print(f"  dado bruto: {raw_size[0]}x{raw_size[1]} px, {len(raw_data)/1e6:.1f} MB, {time.time()-t:.1f}s")
            if len(raw_data) < 24e6 and not dry:
                kv_put(f"frame-{stamp}-z9-raw{VERSION}.pack", raw_data, "application/octet-stream", RAW_TTL)
                out["raw"] = True
        except Exception as e:
            print("  dado bruto falhou:", e)
    fi.close()
    data = make_t2(p, ir_base, west, ak, zmax)
    if len(data) > 24.5e6:
        raise RuntimeError("Pacote T2 grande demais para o KV.")
    if zmax:
        return out, data
    if not dry:
        kv_put(f"t2-{stamp}-{T2_VER}.pack", data, "application/octet-stream", T2_TTL)
    return out, data

def save_index_t2(frames):
    frames = sorted({fr["stamp"]: fr for fr in frames}.values(), key=lambda fr: fr["time"])
    if frames:
        lim = frames[-1]["time"] - T2_HOURS * 3600 * 1000 - 60000
        frames = [fr for fr in frames if fr["time"] >= lim]
        rlim = frames[-1]["time"] - (RAW_TTL - 600) * 1000
        for fr in frames:
            if fr.get("raw") and fr["time"] < rlim:
                fr["raw"] = False
    index = {"updated": int(time.time() * 1000), "band": "C13", "ver": VERSION, "satellite": "GOES-19",
             "t2": {"v": T2_VER, "zmin": T2_ZMIN, "zmax": T2_ZMAX, "lut": t2_lut_b64(), "hours": T2_HOURS, "fmt": T2_FMT,
                    "long": {"v": T2L_VER, "zmax": T2L_ZMAX, "hours": T2L_HOURS, "frames": LONG or []}},
             "raw": {"enc": 1, "cut": RAW_W, "bounds": [SOUTH, RAW_W, NORTH, EAST]},
             "frames": frames}
    if CEL_ON and CEL and time.time() * 1000 - CEL["t"] < 40 * 60000:
        index["cel"] = CEL
    if COR_ON:
        try:
            import cor
            cf = cor.index_field()
            if cf: index["cor"] = cf
            cor.DIRTY = False
        except Exception as e:
            print("  índice da cor falhou:", e)
    kv_put("index.json", json.dumps(index, separators=(",", ":")), "application/json")
    return frames

def t2_test():
    """Teste sem gravar no KV: tamanhos e imagens de exemplo em testes/."""
    global T2_Q, T2_FMT, T2_ENC
    k = list_keys(IR_BAND, hours=2)[0]; stamp, ms, when = stamp_of(k)
    k18 = next((v for v in list_keys(IR_BAND, hours=2, sat="G18") if scan_start(v)[:11] == scan_start(k)[:11]), None)
    os.makedirs("testes", exist_ok=True)
    for spec in os.environ.get("SAT_T2_TRY", "webp:88").split(","):
        parts = spec.split(":"); fmt, q = parts[0], parts[1]; T2_ENC = parts[2] if len(parts) > 2 else "old"
        T2_FMT, T2_Q = fmt, int(q)
        lut = np.frombuffer(t2_lut_bytes(), np.uint8).reshape(256, 3)
        print("== formato", fmt, "qualidade", q, "codificação", T2_ENC)
        try:
            _, data = process_t2(k, stamp, when, k18, dry=True)
        except Exception as e:
            print("  falhou:", e); continue
        hn = int.from_bytes(data[4:8], "little"); head = json.loads(data[8:8 + hn]); base = 8 + hn
        def tile(z, x, y):
            o = head["t"].get(f"{z}/{x}/{y}")
            if not o: return np.zeros((256, 256), np.uint8)
            return np.array(Image.open(io.BytesIO(data[base + o[0]:base + o[0] + o[1]])).convert("L"))
        big = np.vstack([np.hstack([tile(6, x, y) for x in (21, 22, 23)]) for y in (36, 37, 38)])
        Image.fromarray(lut[big]).save(f"testes/t2_{fmt}{q}{T2_ENC}_z6_rs.png")

def long_backfill(ir_keys_all=None, max_new=4):
    """Enche o período longo (1 quadro por hora até T2L_HOURS) com quadros antigos do S3 (só z2–z5)."""
    have = {f["stamp"][:10] for f in LONG}
    now = dt.datetime.utcnow(); done = 0
    for back in range(1, T2L_HOURS):   # V3.53: só até 99 h atrás, longe do corte do long_prune
        t = now - dt.timedelta(hours=back)
        if t.strftime("%Y%m%d%H") in have:
            continue
        try:
            ks = [k for k in list_keys_hour(IR_BAND, t) if stamp_of(k)[2].minute < 10]
            if not ks:
                continue
            k = ks[-1]; stamp, ms, when = stamp_of(k)
            k18 = next((v for v in list_keys_hour(IR_BAND, t, "G18") if scan_start(v)[:11] == scan_start(k)[:11]), None)
            _, data = process_t2(k, stamp, when, k18, zmax=T2L_ZMAX)
            long_add(stamp, ms, data); done += 1
            print(f"  período longo: {stamp} pronto ({len(LONG)} quadros)")
        except Exception as e:
            print("  período longo falhou:", e)
        if done >= max_new:
            break
    long_prune()
    return done

def list_keys_hour(band, t, sat="G19"):
    bucket = BUCKET18 if sat == "G18" else BUCKET
    prefix = f"{PRODUCT}/{t:%Y}/{t.timetuple().tm_yday:03d}/{t:%H}/OR_{PRODUCT}-M6{band}_{sat}"
    r = requests.get(bucket, params={"list-type": "2", "prefix": prefix}, timeout=30)
    r.raise_for_status()
    return sorted(set(re.findall(r"<Key>([^<]+\.nc)</Key>", r.text)))

def main_t2():
    ir_keys = list_keys(IR_BAND, hours=T2_HOURS + 1)
    if not ir_keys:
        raise SystemExit("Nenhum arquivo GOES-19 encontrado.")
    newest = stamp_of(ir_keys[0])[1]
    ir_keys = [k for k in ir_keys if stamp_of(k)[1] >= newest - T2_HOURS * 3600 * 1000][:T2_MAX_FRAMES]
    global LONG
    index = kv_get_json("index.json") or {}
    frames = [fr for fr in index.get("frames", []) if fr.get("t2") == T2_VER] if (index.get("t2") or {}).get("v") == T2_VER else []
    if LONG is None:
        lg = ((index.get("t2") or {}).get("long") or {})
        LONG = list(lg.get("frames", [])) if lg.get("v") == T2L_VER else []
    long_prune()
    have = {fr["stamp"] for fr in frames}
    todo = [(k, *stamp_of(k)) for k in ir_keys if stamp_of(k)[0] not in have]
    if not todo:
        if long_backfill(ir_keys_all=None):
            frames = save_index_t2(frames); return MAX_PER_RUN
        if COR_ON:
            try:
                import cor
                if cor.DIRTY:
                    save_index_t2(frames); print("Índice salvo (cor nova).")
            except Exception as e:
                print("  índice da cor falhou:", e)
        print("Todos os quadros já estão no site. Nada a fazer."); return 0
    full = len(todo) > MAX_PER_RUN
    todo = todo[:MAX_PER_RUN]   # do mais novo pro mais velho
    g18_by_start = {}
    try:
        for k in list_keys(IR_BAND, hours=T2_HOURS + 1, sat="G18"):
            g18_by_start[scan_start(k)] = k
    except Exception as e:
        print("Lista do GOES-18 falhou:", e)
    newest_have = max([fr["time"] for fr in frames] or [0])
    print(f"Faltam {len(todo)} quadro(s) nesta rodada; {len(frames)} já prontos.")
    dirty = 0
    for i, (key, stamp, ms, when) in enumerate(todo):
        st = scan_start(key)
        k18 = g18_by_start.get(st) or next((v for s_, v in g18_by_start.items() if s_[:11] == st[:11]), None)
        if i == 0 and ms >= newest_have and CEL_ON and not (CEL and CEL["t"] >= ms):
            try:
                cel_update(key, ms)   # V3.58: antes do T2, pra funcionar mesmo se o KV estiver sem gravação
            except Exception as e:
                print("  células falharam:", e)
        try:
            out, data = process_t2(key, stamp, when, k18, with_raw=(ms >= newest_have and i == 0 and when.minute % 30 < 10))   # V3.53: bruto só de 30 em 30 min (economiza gravações)
            if when.minute < 10:
                try:
                    long_add(stamp, ms, data)
                except Exception as e:
                    print("  período longo falhou:", e)
        except Exception as e:
            print("  falhou:", e); continue
        frames.append({"stamp": stamp, "time": ms, "t2": T2_VER, "raw": bool(out.get("raw"))})
        dirty += 1
        if i == 0 or dirty >= 3:   # o mais novo aparece logo; depois salva de 3 em 3 (cada gravação conta no limite)
            frames = save_index_t2(frames); dirty = 0
    if dirty:
        frames = save_index_t2(frames)
    print("Pronto:", len(frames), "quadros no site")
    return MAX_PER_RUN if full else 1


# ---------------------------------------------------------------- RAIOS (GLM do GOES-19)
# V11: a cada ~4 min junta os raios (flashes) dos últimos 30 min sobre a América do Sul
# e grava UM arquivo pequeno no KV ("glm-recent.json"). O site desenha as cruzinhas no radar.
GLM_PRODUCT = "GLM-L2-LCFA"
GLM_W, GLM_E, GLM_S, GLM_N = -135.0, -25.0, -57.0, 56.0   # V14: raios também nos EUA, América Central e sul do Canadá
GLM_WINDOW = 60 * 60            # segundos de passado (V12: 1 hora, a aba Raios tem 15/30/60 min)
GLM_EVERY = 10 * 60              # de quanto em quanto tempo grava no KV (cada gravação conta no limite)
_glm_cache = {}                 # arquivo -> lista de (lat, lon, ms)

def glm_time(key):
    m = re.search(r"_s(\d{4})(\d{3})(\d{2})(\d{2})(\d{2})(\d)", key)
    y, doy, H, M, S, t = map(int, m.groups())
    d = dt.datetime(y, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(days=doy - 1, hours=H, minutes=M, seconds=S + t / 10)
    return int(d.timestamp() * 1000)

def glm_list(now):
    keys = []
    for back in (1, 0):
        t = now - dt.timedelta(hours=back)
        prefix = f"{GLM_PRODUCT}/{t:%Y}/{t.timetuple().tm_yday:03d}/{t:%H}/OR_{GLM_PRODUCT}_G19"
        r = requests.get(BUCKET, params={"list-type": "2", "prefix": prefix}, timeout=30)
        r.raise_for_status()
        keys += re.findall(r"<Key>([^<]+\.nc)</Key>", r.text)
    return keys

def glm_var(f, name):
    d = f[name]; a = d[()].astype(np.float64)
    if d.attrs.get("_Unsigned", b"") in (b"true", "true") and d.dtype.kind == "i":
        a = d[()].astype(d.dtype.str.replace("i", "u")).astype(np.float64)
    sc, of = d.attrs.get("scale_factor"), d.attrs.get("add_offset")
    if sc is not None: a = a * float(np.ravel(sc)[0])
    if of is not None: a = a + float(np.ravel(of)[0])
    return a

def glm_read(key):
    import h5py
    r = requests.get(f"{BUCKET}/{key}", timeout=60); r.raise_for_status()
    with h5py.File(io.BytesIO(r.content), "r") as f:
        if "flash_lat" not in f or f["flash_lat"].shape[0] == 0:
            return []
        lat, lon = glm_var(f, "flash_lat"), glm_var(f, "flash_lon")
        ok = (lat >= GLM_S) & (lat <= GLM_N) & (lon >= GLM_W) & (lon <= GLM_E)   # V14: Américas (Sul, Central e do Norte)
        if "flash_quality_flag" in f:
            ok &= f["flash_quality_flag"][()] == 0
    t = glm_time(key) + 10000   # meio do arquivo de 20 s
    return [(round(float(a), 4), round(float(b), 4), t) for a, b in zip(lat[ok], lon[ok])]

def glm_update(write=True):
    now = dt.datetime.now(dt.timezone.utc); now_ms = int(now.timestamp() * 1000)
    keys = [k for k in glm_list(now) if now_ms - glm_time(k) <= GLM_WINDOW * 1000]
    for k in list(_glm_cache):
        if k not in keys:
            del _glm_cache[k]
    new = [k for k in keys if k not in _glm_cache]
    for k in new:
        try:
            _glm_cache[k] = glm_read(k)
        except Exception as e:
            print("  raio: arquivo falhou", k.split("/")[-1][:40], e)
    pts = [p for k in sorted(_glm_cache) for p in _glm_cache[k]]
    if not keys:
        print("  raio: nenhum arquivo GLM recente"); return
    base = min(p[2] for p in pts) if pts else now_ms
    flat = []
    for la, lo, t in pts:
        flat += [int(round(la * 1000)), int(round(lo * 1000)), int((t - base) / 1000)]   # V13: 0,001° (~100 m)
    newest = max(glm_time(k) for k in keys) + 20000
    body = json.dumps({"made": now_ms, "s": 1000, "base": base, "newest": newest, "window": GLM_WINDOW, "n": len(pts), "p": flat},
                      separators=(",", ":")).encode()
    if not write:
        return
    kv_put("glm-recent.json", body, "application/json", 3600)
    print(f"  raio: {len(pts)} raios na última hora ({len(new)} arquivos novos), {len(body)/1e3:.0f} kB")

def glm_thread(stop_at):
    import threading
    def run():
        while time.time() < stop_at:
            t = time.time()
            try:
                glm_update()
            except Exception as e:
                print("  raio falhou:", e)
            time.sleep(max(20, GLM_EVERY - (time.time() - t)))
    th = threading.Thread(target=run, daemon=True); th.start(); return th

def loop(minutes):
    """Fica ligado por alguns minutos, conferindo a cada 2 min se saiu imagem nova.
    O GitHub só costuma rodar o robô 1 vez por hora, então ele mesmo fica esperando."""
    import time as _t
    fim = _t.time() + minutes * 60
    if os.environ.get("GLM", "1") != "0":
        glm_thread(fim - 30)   # V11: raios rodam junto, numa linha separada
    while True:
        more = 0
        cor_left = 0
        if COR_ON:
            try:
                import cor
                cor_left = cor.step(3)
            except Exception as e:
                print("Cor natural falhou:", e)
        try:
            more = (main_t2() if T2_ON else main()) or 0
            if cor_left > 0 and more < MAX_PER_RUN:
                more = MAX_PER_RUN   # ainda enchendo a cor: emenda direto
        except SystemExit as e:
            print(e)
        except Exception as e:
            print("Rodada falhou:", e)
        if _t.time() + (30 if more >= MAX_PER_RUN else 120) > fim:
            break
        _t.sleep(5 if more >= MAX_PER_RUN else 120)   # V3.25: enchendo as 24 h, emenda direto

if __name__ == "__main__":
    mins = float(os.environ.get("LOOP_MINUTES", "0") or 0)
    if mins > 0:
        loop(mins)
    elif os.environ.get("SAT_T2_TEST"):
        t2_test()
    else:
        main_t2() if T2_ON else main()
