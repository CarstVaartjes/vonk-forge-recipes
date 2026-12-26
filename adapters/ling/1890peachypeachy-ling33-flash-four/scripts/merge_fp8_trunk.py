"""Build Ling-3.3-flash-NVFP4-FP8T: Xylolabs NVFP4 routed experts plus the official FP8 trunk.

Expert shards are hard links. The two official files are rewritten without any routed experts. Run on each node.
"""
import json, os, re, struct, sys
M = "/var/tmp/models/"
X, F, O = M + "Ling-3.3-flash-NVFP4/", M + "Ling-3.3-flash-fp8trunk/", M + "Ling-3.3-flash-NVFP4-FP8T/"
EXPERT = re.compile(r"\.mlp\.experts\.")
if os.path.exists(O + "MERGED_OK"): sys.exit("already merged")
os.makedirs(O, exist_ok=True)
wm = json.load(open(X + "model.safetensors.index.json"))["weight_map"]
shards = {f: [k for k in wm if wm[k] == f] for f in set(wm.values())}
new = {}
for f, ks in shards.items():
    kinds = {bool(EXPERT.search(k)) for k in ks}
    assert len(kinds) == 1, f
    if kinds == {True}:
        if not os.path.exists(O + f): os.link(X + f, O + f)
        new.update(dict.fromkeys(ks, f))
def header(p):
    with open(p, "rb") as h:
        n = struct.unpack("<Q", h.read(8))[0]
        return 8 + n, json.loads(h.read(n))
for i, f in enumerate(sorted(x for x in os.listdir(F) if x.endswith(".safetensors"))):
    base, d = header(F + f)
    keep = sorted((k for k in d if k != "__metadata__" and not EXPERT.search(k)), key=lambda k: d[k]["data_offsets"][0])
    out, pos = {"__metadata__": {"format": "pt"}}, 0
    for k in keep:
        a, b = d[k]["data_offsets"]
        out[k] = dict(d[k], data_offsets=[pos, pos + b - a]); pos += b - a
    h = json.dumps(out, separators=(",", ":")).encode(); h += b" " * (-len(h) % 8)
    name = f"trunk-fp8-{i + 1:05d}.safetensors"
    with open(F + f, "rb") as r, open(O + name + ".part", "wb") as w:
        w.write(struct.pack("<Q", len(h)) + h)
        for k in keep:
            a, b = d[k]["data_offsets"]; r.seek(base + a); left = b - a
            while left:
                c = r.read(min(left, 16 << 20)); assert c; w.write(c); left -= len(c)
    os.replace(O + name + ".part", O + name)
    assert not set(keep) & set(new); new.update(dict.fromkeys(keep, name))
missing = {k for k in wm if k not in new}
assert not missing, sorted(missing)[:5]
assert all(k.endswith("_scale_inv") for k in set(new) - set(wm))
json.dump({"metadata": {}, "weight_map": new}, open(O + "model.safetensors.index.json", "w"))
c, o = json.load(open(X + "config.json")), json.load(open(F + "config.json"))
def slot(cfg): return cfg if "quantization_config" in cfg else cfg["text_config"]
slot(c)["quantization_config"] = dict(slot(o)["quantization_config"], expert_dtype="nvfp4a16")
json.dump(c, open(O + "config.json", "w"), indent=1)
for f in os.listdir(X):
    if os.path.isfile(X + f) and not f.endswith(".safetensors") and f not in ("config.json", "hf_quant_config.json", "model.safetensors.index.json") and not os.path.exists(O + f):
        os.link(X + f, O + f)
open(O + "MERGED_OK", "w").write(f"{len(new)} tensors\n"); print("MERGED_OK", len(new))
