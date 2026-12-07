import json, requests
UA = {"user-agent": "Inflow weather site test", "accept": "application/geo+json"}
r = requests.get("https://api.weather.gov/alerts/active?event=Tornado%20Warning,Severe%20Thunderstorm%20Warning", headers=UA, timeout=30)
print("NWS", r.status_code, r.headers.get("access-control-allow-origin"))
j = r.json(); fs = j.get("features", [])
print("avisos:", len(fs))
for f in fs[:2]:
    p = f["properties"]; print(p["event"], (f.get("geometry") or {}).get("type"), p.get("ends"), json.dumps(p.get("parameters"))[:300])
r = requests.get("https://mesonet.agron.iastate.edu/geojson/nexrad_attr.py", headers={"user-agent": UA["user-agent"]}, timeout=30)
print("IEM", r.status_code, r.headers.get("access-control-allow-origin"), len(r.content))
j = r.json(); fs = j.get("features", [])
print("atributos:", len(fs))
for f in fs[:3]:
    print(json.dumps(f)[:400])
inter = [f for f in fs if str(f["properties"].get("tvs", f["properties"].get("TVS"))) not in ("NONE", "None", "") or str(f["properties"].get("meso", f["properties"].get("MESO"))) not in ("NONE", "None", "")]
print("com tvs/meso:", len(inter)); [print(json.dumps(f["properties"])[:300]) for f in inter[:3]]
