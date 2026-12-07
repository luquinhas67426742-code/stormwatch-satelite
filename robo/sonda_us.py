import json, requests, datetime as dt
H = {"user-agent": "Inflow weather site test"}
def show(name, url, n=600):
    try:
        r = requests.get(url, headers=H, timeout=40)
        print("==", name, r.status_code, r.headers.get("content-type"), r.headers.get("access-control-allow-origin"), len(r.content))
        print(r.text[:n].replace("\n", " | "))
    except Exception as e:
        print("==", name, "ERRO", e)
show("metar", "https://aviationweather.gov/api/data/metar?bbox=-35,-60,-20,-45&format=json", 900)
d = dt.datetime.utcnow(); h = 12 if d.hour >= 14 else 0; ts = d.strftime("%Y%m%d") + f"{h:02d}00"
for st in ("SBPA", "SBCT", "83971", "83840"):
    show("iem raob " + st, f"https://mesonet.agron.iastate.edu/json/raob.py?ts={ts}&station={st}", 500)
show("uwyo wsgi", f"https://weather.uwyo.edu/wsgi/sounding?datetime={d:%Y-%m-%d} {h:02d}:00:00&id=83840&type=TEXT:LIST&src=UNKNOWN", 700)
show("uwyo cgi", f"https://weather.uwyo.edu/cgi-bin/sounding?region=samer&TYPE=TEXT%3ALIST&YEAR={d:%Y}&MONTH={d:%m}&FROM={d:%d}{h:02d}&TO={d:%d}{h:02d}&STNM=83840", 700)
