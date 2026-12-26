"""Diagnostic (writes nothing outside data/skims/closure/_test/diag): rerun skim_v2's first chunk with the V0-map
check turned into a report of helix residuals for each candidate map.  The real code in src/ is not changed."""
import sys, inspect, json, types
sys.path.insert(0, "src")
import deviant.skim_v2 as S
src = inspect.getsource(S)
old = """            if best[0] < 0.9:
                raise D.DecodeError(f"V0 daughter product indices {prods} not resolved: best {best}")"""
new = """            _rep = {}
            for perm in itertools.permutations([0, 1], 2):
                mp = dict(zip(prods, perm)); res = []; miss = 0
                for k in sub:
                    s = mp[int(V["dau_prod"][k])]; T = U[s]
                    sel = np.where(T["evi"] == dev[k])[0]
                    if V["dau_key"][k] >= len(sel):
                        miss += 1; continue
                    j = sel[V["dau_key"][k]]
                    R = T["pt"][j] / K_CURV
                    cx = T["vx"][j] + T["q"][j] * R * np.sin(T["phi"][j]); cy = T["vy"][j] - T["q"][j] * R * np.cos(T["phi"][j])
                    iv = np.repeat(np.arange(len(V["vx"])), V["dau_n"])[k]
                    res.append(float(np.hypot(V["vx"][iv] - cx, V["vy"][iv] - cy) - R))
                r = np.abs(np.array(res))
                _rep[str(mp)] = dict(n=len(sub), key_out_of_range=miss, quantiles=np.quantile(r, [0.1, 0.5, 0.9]).tolist() if len(r) else None)
            _rep["n_events_chunk"] = int(ne); _rep["n_v0"] = int(nv.sum()); _rep["coll_sizes"] = {int(s): int(len(U[s]["pt"])) for s in U}
            _rep["v0_vx_q"] = np.quantile(V["vx"], [0.1, 0.5, 0.9]).tolist(); _rep["trk_vx_q"] = np.quantile(U[0]["vx"], [0.1, 0.5, 0.9]).tolist()
            _rep["dau_key_max"] = int(V["dau_key"].max()); _rep["v0_first_event"] = int(V["evi"].min())
            _ch = U[0]["evi"][(U[0]["q"] != 0)]; _hp = U[0]["evi"][(U[0]["q"] != 0) & (U[0]["hp"] == 1)]
            _c = np.bincount(_ch, minlength=ne); _h = np.bincount(_hp, minlength=ne); _vv = np.bincount(V["evi"], minlength=ne)
            _rep["charged_per_event_q50"] = {"0-400": float(np.median(_c[:400])), "400-": float(np.median(_c[400:]))}
            _rep["hp_per_event_q50"] = {"0-400": float(np.median(_h[:400])), "400-": float(np.median(_h[400:]))}
            _z = np.where(_vv > 0)[0]; _rep["first_events_with_v0"] = _z[:5].tolist()
            _rep["events_hp_lt_5"] = int((_h < 5).sum()); _rep["first_event_hp_ge_5"] = int(np.argmax(_h >= 5))
            _rep["ids_first"] = [int(x) for x in ids[0]] if "ids" in dir() else None; _rep["best"] = str(best)
            print("DIAG", json.dumps(_rep))
            if best[0] < 0.9:
                raise D.DecodeError(f"V0 daughter product indices {prods} not resolved: best {best}")"""
assert src.count(old) == 1
src = src.replace(old, new).replace("import numpy as np", "import numpy as np\nimport json", 1)
m = types.ModuleType("deviant.skim_v2_diag"); m.__file__ = S.__file__; m.__package__ = "deviant"
exec(compile(src, "skim_v2_diag", "exec"), m.__dict__)
url = sys.argv[1]
out = __import__("pathlib").Path("data/skims/closure/_test/diag") / sys.argv[2]
try:
    m.skim_file_v2(url, out, is_mc=False, dataset="data_G", file_size=int(sys.argv[3]), max_events=int(sys.argv[4]), streams=8)
    print("no error with", sys.argv[4], "events")
except Exception as e:
    print("ERROR", repr(e)[:300])
