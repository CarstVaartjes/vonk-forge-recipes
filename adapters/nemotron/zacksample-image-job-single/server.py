"""Nemotron-Labs-Image-30B-A3B (NVFP4) on one Spark: a small image page + API.
    POST /api/generate {"prompt", "width", "height", "n" (1-4), "seed"?} -> {"images": [png base64...], "seconds"}
The generator (vLLM) and the pixel decoder share this process; one request runs at a time.
Settings follow NVIDIA's card (temperature 0.9, top-p 1), with TP=1 and a memory cap (GPU_MEM, default 0.25 of the
Spark's memory: ~30 GB, plenty for 4 images at once).
"""
import base64, io, json, os, re, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoModel, AutoTokenizer
from vllm import LLM, SamplingParams

MODEL = Path(os.environ.get("MODEL_DIR", str(Path.home() / "models/nemotron-labs-image-30b-a3b-nvfp4")))
HOST, PORT = os.environ.get("HOST", "127.0.0.1"), int(os.environ.get("PORT", "8470"))
MEM = float(os.environ.get("GPU_MEM", "0.25"))
PATCH = 16
SYSTEM = ("Generate an image matching the requested resolution by detailing the color, quantity, text, shape, size, "
          "texture, spatial relationships of the objects and background.")
OUT = Path(__file__).parent / "out"
OUT.mkdir(exist_ok=True)

tok = AutoTokenizer.from_pretrained(str(MODEL), trust_remote_code=True)
IMG_START, IMG_END, ROW = (tok.convert_tokens_to_ids(t) for t in ("<|img_start|>", "<|img_end|>", "<|vis_row|>"))
VIS = tok.unitron_token_ranges["vision"]
V0, V1 = int(VIS["start_id"]), int(VIS["end_id"])

llm = LLM(model=str(MODEL), tokenizer=str(MODEL), trust_remote_code=True, tensor_parallel_size=1,
          moe_backend=os.environ.get("MOE_BACKEND") or "auto", dtype="bfloat16", max_model_len=6144,
          gpu_memory_utilization=MEM, enforce_eager=os.environ.get("EAGER", "0") == "1", seed=42,
          max_num_seqs=4, load_format=os.environ.get("LOAD_FORMAT", "instanttensor"),
          quantization=os.environ.get("QUANT") or None)
dec = AutoModel.from_pretrained(str(MODEL / "Nemotron-Labs-Image-Tokenizer"), trust_remote_code=True,
                                dtype=torch.bfloat16).to("cuda:0").eval()
lock = threading.Lock()


# The model writes "\n<|img_start|>height=H width=W<|vis_row|>" before the picture, sampling each digit, and at
# temperature 0.9 it sometimes gets its own size wrong (1184x880 came out as "height=832 width=1164"). So the server
# writes that header into the prompt and the model only draws rows. With a vision-only lm_head
# (config.lm_head_row_offset) it then can't sample a text token at all.
def header_ids(w, h):
    return [NEWLINE, IMG_START] + \
        tok.encode(f"height={h} width={w}", add_special_tokens=False) + [ROW]


NEWLINE = tok.encode("\n", add_special_tokens=False)[-1]
assert header_ids(1024, 1024) == [1010, 131072, 7911, 1061, 1049, 1048, 1050, 1052, 5465, 1061, 1049, 1048, 1050, 1052, 131074], \
    header_ids(1024, 1024)


def codes_of(ids, w, h):
    """the drawn rows (the first row is already open: the prompt ends with <|vis_row|>) -> codebook indices"""
    rows, row = [], []
    for t in ids:
        if t == IMG_END:
            break
        if t == ROW:
            rows.append(row)
            row = []
        elif V0 <= t < V1:
            row.append(t - V0)
        else:
            raise ValueError(f"token {t} inside the image grid")
    rows.append(row)
    gh, gw = h // PATCH, w // PATCH
    if len(rows) != gh or any(len(r) != gw for r in rows):
        raise ValueError(f"grid {len(rows)} rows ({sorted(set(map(len, rows)))} wide), wanted {gh}x{gw}")
    return [c for r in rows for c in r], (gh, gw)


def generate(prompt, w, h, n=1, seed=None):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Generate a {w}x{h} image.\n\n{prompt}"}]
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True, enable_thinking=False, return_tensors=None)
    if isinstance(ids, dict):
        ids = ids["input_ids"]
    ids = list(ids) + header_ids(w, h)
    sp = SamplingParams(temperature=0.9, top_p=1.0, top_k=-1, max_tokens=(h // PATCH) * (w // PATCH + 1) + 8,
                        seed=seed, n=n, detokenize=False, stop_token_ids=[IMG_END])   # only the ids are used; detokenizing every picture token cost ~30%
    t0 = time.time()
    res = llm.generate([{"prompt_token_ids": ids}], sp, use_tqdm=False)[0]
    t1 = time.time()
    out, errors = [], []
    for o in res.outputs:
        try:
            codes, grid = codes_of(list(o.token_ids), w, h)
        except ValueError as e:
            errors.append(str(e))
            continue
        with torch.inference_mode():
            px = dec.pack_decode(indices_list=[torch.tensor(codes, dtype=torch.long, device="cuda:0")], grid_sizes=[grid])[0]
        img = Image.fromarray(((px.float().clamp(-1, 1) + 1) / 2 * 255).round().to(torch.uint8).permute(1, 2, 0).cpu().numpy())
        name = time.strftime("%Y%m%d-%H%M%S") + f"-{len(out)}.png"
        img.save(OUT / name)
        open(OUT / (name[:-4] + ".txt"), "w").write(f"{w}x{h} seed={seed}\n{prompt}\n")
        b = io.BytesIO()
        img.save(b, "PNG")
        out.append(base64.b64encode(b.getvalue()).decode())
    toks = sum(len(o.token_ids) for o in res.outputs)
    return {"images": out, "errors": errors, "seconds": round(time.time() - t0, 1), "gen_seconds": round(t1 - t0, 1),
            "tokens": toks, "tok_per_s": round(toks / max(t1 - t0, 1e-6), 1)}


# warm-up: the first request after a start ran at ~60 tok/s instead of ~88 (kernel autotuning), so pay it here
_w = tok.apply_chat_template([{"role": "user", "content": "Generate a 1024x1024 image.\n\nwarm-up"}], tokenize=True,
                             add_generation_prompt=True, enable_thinking=False, return_tensors=None)
_w = list(_w["input_ids"] if isinstance(_w, dict) else _w) + header_ids(1024, 1024)
for _n in (1, 4):
    llm.generate([{"prompt_token_ids": _w}], SamplingParams(max_tokens=400, n=_n, detokenize=False), use_tqdm=False)

PAGE = (Path(__file__).parent / "index.html")


class H(BaseHTTPRequestHandler):
    def _send(self, code, body, ctype="application/json"):
        b = body if isinstance(body, bytes) else json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(b)))
        self.end_headers()
        self.wfile.write(b)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        if self.path == "/api/health":
            return self._send(200, {"ok": True, "busy": lock.locked()})
        self._send(404, {"error": "not found"})

    def do_POST(self):
        if self.path != "/api/generate":
            return self._send(404, {"error": "not found"})
        try:
            q = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            prompt = str(q.get("prompt", "")).strip()[:4000]
            w, h = int(q.get("width", 1024)), int(q.get("height", 1024))
            n = max(1, min(4, int(q.get("n", 1))))
            seed = q.get("seed")
            seed = int(seed) if seed not in (None, "") else None
            if not prompt or w % PATCH or h % PATCH or not (256 <= w <= 1536 and 256 <= h <= 1536) or (w // PATCH + 1) * (h // PATCH) > 5600:
                return self._send(400, {"error": "need a prompt and a size in multiples of 16, up to about 1248x1248"})
        except (ValueError, TypeError) as e:
            return self._send(400, {"error": str(e)})
        with lock:
            try:
                self._send(200, generate(prompt, w, h, n, seed))
            except Exception as e:  # noqa: BLE001 - report it to the page
                self._send(500, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    print(f"serving on {HOST}:{PORT}", flush=True)
    ThreadingHTTPServer((HOST, PORT), H).serve_forever()
