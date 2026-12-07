"""Roda as células uma vez (teste / publicação imediata no GitHub)."""
import os, sys, datetime as dt
sys.path.insert(0, os.path.dirname(__file__))
import satelite as S
try:
    S.glm_update()
except Exception as e:
    print("raios (KV) falhou, segue com o cache:", e)
print("raios no cache:", sum(len(v) for v in S._glm_cache.values()))
now = dt.datetime.utcnow()
ks = []
for back in (0, 1):
    ks += S.list_keys_hour(S.IR_BAND, now - dt.timedelta(hours=back))
ks = sorted(set(ks))
key = ks[-1]; st, ms, when = S.stamp_of(key)
print("quadro", st)
S.cel_update(key, ms)
print("ok", len(S.CEL["c"]), "células")
