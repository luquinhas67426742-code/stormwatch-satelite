#!/usr/bin/env python3
"""Robô de avisos da América do Sul (Prev Vortex).
Lê os canais CAP oficiais, guarda só o que está valendo e grava avisos-as.json.
Precisa só do shapely (junta os municípios numa mancha só e recorta na costa)."""
import json, math, sys, time
import urllib.request
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path

import shapely
from shapely.geometry import Polygon, shape

FONTES = {
    "BRA": ("INMET", "https://apiprevmet3.inmet.gov.br/avisos/ativos"),
    "ARG": ("SMN", "https://ssl.smn.gob.ar/CAP/AR.php"),
    "PRY": ("DMH", "https://cap-sources.s3.amazonaws.com/py-dmh-es/rss.xml"),
    "ECU": ("INAMHI", "https://cap-sources.s3.amazonaws.com/ec-inamhi-es/rss.xml"),
    "GUY": ("Hydromet", "https://cap-sources.s3.amazonaws.com/gy-hms-en/rss.xml"),
    "COL": ("IDEAM", "https://alertascap.ideam.gov.co/ospa/xml"),
    "URY": ("INUMET", "https://www.inumet.gub.uy/reportes/riesgo/rss.xml"),
    "SUR": ("MDS", "https://cap-sources.s3.amazonaws.com/sr-meteo-en/rss.xml"),
}
# Mesmas três cores do INMET
NIVEL = {"Minor": 1, "Moderate": 1, "Severe": 2, "Extreme": 3}
NOME = {1: "Perigo Potencial", 2: "Perigo", 3: "Grande Perigo"}
MAX_ITENS, MAX_BYTES = 600, 5_000_000
BRT = timezone(timedelta(hours=-3))


def baixa(url):
    if not url.startswith(("https://", "http://")):
        raise ValueError("endereço inválido")
    req = urllib.request.Request(url, headers={"User-Agent": "PrevVortex-avisos/1.0"})
    for tent in range(3):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                dado = r.read(MAX_BYTES + 1)
            if len(dado) > MAX_BYTES:
                raise ValueError("arquivo grande demais")
            if b"<!DOCTYPE" in dado[:2000] or b"<!ENTITY" in dado:
                raise ValueError("XML recusado")
            return dado
        except Exception:
            if tent == 2:
                raise
            time.sleep(2 * (tent + 1))


tag = lambda e: e.tag.rsplit("}", 1)[-1]
filhos = lambda e, n: [c for c in e if tag(c) == n]


def txt(e, n):
    c = filhos(e, n)
    return (c[0].text or "").strip() if c else ""


def data(t):
    try:
        d = datetime.fromisoformat(t.replace("Z", "+00:00"))
        return d if d.tzinfo else None
    except ValueError:
        return None


def links(raiz):
    out = []
    for it in raiz.iter():
        if tag(it) == "item":
            u = txt(it, "link") or txt(it, "guid")
        elif tag(it) == "entry":
            l = [c.get("href") for c in filhos(it, "link") if c.get("href")]
            u = l[0] if l else ""
        else:
            continue
        if u and u not in out:
            out.append(u)
    return out[:MAX_ITENS]


def simplifica(p, tol=0.03):
    """Douglas-Peucker: tira pontos que não mudam o desenho."""
    if len(p) < 5:
        return p
    manter, pilha = {0, len(p) - 1}, [(0, len(p) - 1)]
    # anel fechado: divide no ponto mais distante do começo
    m = max(range(len(p)), key=lambda i: math.dist(p[i], p[0]))
    manter.add(m)
    pilha = [(0, m), (m, len(p) - 1)]
    while pilha:
        a, b = pilha.pop()
        (x1, y1), (x2, y2) = p[a], p[b]
        L = math.hypot(x2 - x1, y2 - y1)
        pior, k = 0, None
        for i in range(a + 1, b):
            x, y = p[i]
            d = abs((x2 - x1) * (y1 - y) - (x1 - x) * (y2 - y1)) / L if L else math.dist(p[i], p[a])
            if d > pior:
                pior, k = d, i
        if k is not None and pior > tol:
            manter.add(k)
            pilha += [(a, k), (k, b)]
    return [p[i] for i in sorted(manter)]


def aneis(area):
    out = []
    for e in filhos(area, "polygon"):
        p = []
        for par in (e.text or "").split():
            try:
                la, lo = map(float, par.split(",")[:2])
            except ValueError:
                continue
            if -60 <= la <= 16 and -95 <= lo <= -25:
                p.append((round(lo, 3), round(la, 3)))
        if len(p) >= 3:
            if p[0] != p[-1]:
                p.append(p[0])
            s = simplifica(p)
            if len(s) >= 4:
                out.append([[list(c) for c in s]])
    for e in filhos(area, "circle"):
        try:
            c, r = (e.text or "").split()
            la, lo = map(float, c.split(","))
            r = float(r)
        except ValueError:
            continue
        if r > 0:
            g = [[round(lo + r / 111 / math.cos(math.radians(la)) * math.cos(a * math.pi / 12), 3),
                  round(la + r / 111 * math.sin(a * math.pi / 12), 3)] for a in range(24)]
            out.append([g + [g[0]]])
    return out


PAISES = Path(__file__).resolve().parent.parent / "dados" / "paises-as.json"


def limpa(geo, terra):
    """Junta os pedaços, fecha frestas de até uns 10 km e recorta na costa."""
    ps = [shapely.make_valid(Polygon(p[0])) for p in geo]
    g = shapely.unary_union(ps).buffer(0.05).buffer(-0.05)
    if terra is None:
        return shapely.make_valid(g)
    r = shapely.make_valid(g.intersection(terra))
    # aviso de mar: só sobraria uma tirinha na costa, então fica sem mancha
    return r if r.area > 0.15 * g.area else Polygon()


def coords(g):
    out = []
    for q in getattr(g, "geoms", [g]):
        if q.geom_type == "Polygon" and q.area > 0.004:
            q = q.simplify(0.02)
            out.append([[[round(x, 3), round(y, 3)] for x, y in q.exterior.coords]]
                       + [[[round(x, 3), round(y, 3)] for x, y in r.coords] for r in q.interiors if Polygon(r).area > 0.02])
    return out


def le_cap(dado, agora):
    r = ET.fromstring(dado)
    if tag(r) != "alert":
        r = next((e for e in r.iter() if tag(e) == "alert"), None)
    if r is None or txt(r, "status") != "Actual":
        return None
    ref = [x.split(",")[1] for x in txt(r, "references").split() if x.count(",") >= 2]
    alerta = {"id": txt(r, "identifier"), "ref": ref, "avisos": []}
    if txt(r, "msgType") not in ("Alert", "Update"):
        return alerta  # cancelamento: só serve para derrubar os antigos
    infos = filhos(r, "info")
    lng = [i for i in infos if txt(i, "language").lower()[:2] in ("pt", "es")]
    for i in lng or infos:
        fim = data(txt(i, "expires"))
        ini = data(txt(i, "onset")) or data(txt(i, "effective")) or data(txt(r, "sent"))
        niv = NIVEL.get(txt(i, "severity"))
        if not (fim and ini and niv) or fim <= agora or "Past" == txt(i, "urgency"):
            continue
        nomes, geo = [], []
        for a in filhos(i, "area"):
            geo += aneis(a)
            if txt(a, "areaDesc"):
                nomes.append(txt(a, "areaDesc"))
        if geo:
            alerta["avisos"].append((txt(i, "event")[:80], niv, ini, fim, "; ".join(nomes)[:240], geo))
    return alerta


def brasil(agora):
    """O INMET tem uma lista pronta que já diz quais avisos foram encerrados."""
    nome, url = FONTES["BRA"]
    try:
        j = json.loads(baixa(url))
        av, vistos = [], set()
        for a in (j.get("hoje") or []) + (j.get("futuro") or []):
            if a["id"] in vistos or a.get("encerrado") or a["severidade"] not in NOME.values():
                continue
            vistos.add(a["id"])
            ini, fim = (a[f"data_{k}"][:10] + "T" + a[f"hora_{k}"][:5] for k in ("inicio", "fim"))
            if data(fim + ":00-03:00") <= agora:
                continue
            g = json.loads(a["poligono"]) if isinstance(a["poligono"], str) else a["poligono"]
            ps = [g["coordinates"]] if g["type"] == "Polygon" else g["coordinates"]
            ps = [[[list(c) for c in simplifica([(round(x, 3), round(y, 3)) for x, y, *_ in p[0]])]] for p in ps]
            uf = a["estados"] if isinstance(a["estados"], str) else ", ".join(a["estados"])
            uf = ", ".join(x.strip() for x in uf.split(","))
            av.append([a["descricao"], a["severidade"], ini, fim, uf, {"type": "MultiPolygon", "coordinates": ps}, "BRA"])
        return "BRA", {"fonte": nome, "ok": True, "avisos": len(av)}, av
    except Exception as e:
        return "BRA", {"fonte": nome, "ok": False, "erro": type(e).__name__}, []


def pais(cod, agora):
    if cod == "BRA":
        return brasil(agora)
    nome, url = FONTES[cod]
    try:
        us = links(ET.fromstring(baixa(url)))
    except Exception as e:
        return cod, {"fonte": nome, "ok": False, "erro": type(e).__name__}, []
    falhas, lidos = 0, []

    def um(u):
        try:
            return le_cap(baixa(u), agora)
        except Exception:
            return "falha"

    with ThreadPoolExecutor(4) as ex:
        for x in ex.map(um, us):
            if x == "falha":
                falhas += 1
            elif x:
                lidos.append(x)
    mortos = {r for x in lidos for r in x["ref"]}
    juntos = {}
    for x in lidos:
        if x["id"] in mortos:
            continue
        for ev, niv, ini, fim, area, geo in x["avisos"]:
            g = juntos.setdefault((ev.lower(), niv, ini, fim), [ev, set(), []])
            if area:
                g[1].add(area)
            g[2] += geo
    F = lambda d: d.astimezone(BRT).strftime("%Y-%m-%dT%H:%M")
    mapa = json.loads(PAISES.read_text(encoding="utf-8"))
    terra = shapely.make_valid(shape(mapa[cod])).buffer(0.03) if cod in mapa else None
    formas = {k: limpa(v[2], terra) for k, v in juntos.items()}
    av = []
    for k, v in juntos.items():
        g = formas[k]
        # o nível mais grave do mesmo fenômeno fica por cima, sem sobrepor cores
        for k2, g2 in formas.items():
            if k2[0] == k[0] and k2[1] > k[1] and k2[2] <= k[2] and k2[3] >= k[3]:
                g = g.difference(g2)
        # coordenadas vazias = aviso só no mar: entra na lista, sem mancha
        av.append([v[0], NOME[k[1]], F(k[2]), F(k[3]), "; ".join(sorted(v[1]))[:240],
                   {"type": "MultiPolygon", "coordinates": coords(g)}, cod])
    av.sort(key=lambda a: (-[n for n, m in NOME.items() if m == a[1]][0], a[2]))
    ok = not us or falhas < len(us) / 2
    return cod, {"fonte": nome, "ok": ok, "lidos": len(us), "falhas": falhas, "avisos": len(av)}, av if ok else []


def main(saida):
    agora = datetime.now(timezone.utc)
    with ThreadPoolExecutor(4) as ex:
        res = list(ex.map(lambda c: pais(c, agora), FONTES))
    out = {"em": agora.astimezone(BRT).strftime("%Y-%m-%dT%H:%M"),
           "fontes": {c: f for c, f, _ in res}, "avisos": [a for _, _, l in res for a in l]}
    for c, f, _ in res:
        print(c, f)
    if not any(f["ok"] for f in out["fontes"].values()):
        sys.exit("Nenhuma fonte respondeu: mantendo o arquivo anterior.")
    with open(saida, "w", encoding="utf-8") as h:
        json.dump(out, h, ensure_ascii=False, separators=(",", ":"))
    print(len(out["avisos"]), "avisos valendo")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "avisos-as.json")
