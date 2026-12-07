import re, requests, datetime as dt
H = {"user-agent": "Inflow weather site test"}
d = dt.datetime.utcnow()
for st, h in (("83840", 12), ("83971", 12), ("83840", 0)):
    day = d if h == 12 else d
    u = f"https://weather.uwyo.edu/wsgi/sounding?datetime={day:%Y-%m-%d} {h:02d}:00:00&id={st}&type=TEXT:LIST&src=UNKNOWN"
    r = requests.get(u, headers=H, timeout=40)
    pre = re.findall(r"<pre>(.*?)</pre>", r.text, re.S | re.I)
    print("==", st, h, r.status_code, len(r.text), "pre:", len(pre))
    for p in pre[:2]:
        print(p[:900].replace("\n", " | "))
    m = re.search(r"<h2>(.*?)</h2>", r.text, re.S); print("h2:", m.group(1)[:200] if m else None)
    u2 = f"https://weather.uwyo.edu/wsgi/sounding?datetime={day:%Y-%m-%d} {h:02d}:00:00&id={st}&type=TEXT:CSV&src=UNKNOWN"
    r = requests.get(u2, headers=H, timeout=40); print("CSV", r.status_code, r.headers.get("content-type"), r.text[:500].replace("\n", " | "))
