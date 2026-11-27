"""A tiny local website for talking to your trained GPT (just for fun, not graded).

Run from the MSTIM folder:   python web/server.py
Then open                    http://localhost:8000

Only uses the Python standard library + the homework code (it imports it, never changes it).
Leave the web/ folder out of the submission zip.
"""
import argparse
import glob
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from generate import load_model, sample_next  # noqa: E402
from tokenizer import BPETokenizer  # noqa: E402

STATE = {"models": {}, "tok": None, "ckpt_dir": None}
LOCK = threading.Lock()  # one generation at a time


def list_models():
    out = []
    for path in sorted(glob.glob(os.path.join(STATE["ckpt_dir"], "*.pt"))):
        run_id = os.path.splitext(os.path.basename(path))[0]
        try:
            ck = torch.load(path, map_location="cpu")
            c = ck["model_config"]
            out.append({"run_id": run_id, "val_loss": round(float(ck.get("val_loss", 0)), 3),
                        "step": ck.get("step"), "n_layer": c["n_layer"], "n_embd": c["n_embd"]})
        except Exception:
            out.append({"run_id": run_id})
    return out


def get_model(run_id):
    if run_id not in STATE["models"]:
        path = os.path.join(STATE["ckpt_dir"], f"{os.path.basename(run_id)}.pt")
        STATE["models"][run_id] = load_model(path, "cpu")
    return STATE["models"][run_id]


@torch.no_grad()
def stream_text(model, ids, max_new_tokens, temperature, top_k, top_p, stop_at_blank_line):
    """Yield new text piece by piece. The context window slides, so it can go past block_size."""
    tok = STATE["tok"]
    T = model.config.block_size
    gen = torch.Generator()
    gen.seed()
    start, sent = len(ids), ""
    for _ in range(max_new_tokens):
        logits, _ = model(torch.tensor([ids[-T:]], dtype=torch.long))  # only the last T tokens fit
        ids.append(sample_next(logits[0, -1], temperature, top_k, top_p, gen))
        text = tok.decode(ids[start:])
        done = stop_at_blank_line and "\n\n" in text
        if done:
            text = text[:text.index("\n\n")]  # the character finished speaking
        elif text.endswith("�"):
            continue  # half of a multi-byte letter: wait for the rest
        if len(text) > len(sent):
            yield text[len(sent):]
            sent = text
        if done:
            return


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass  # keep the terminal quiet

    def _send(self, code, body, ctype):
        data = body.encode("utf-8") if isinstance(body, str) else body
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path in ("/", "/index.html"):
            with open(os.path.join(HERE, "index.html"), "rb") as f:
                self._send(200, f.read(), "text/html; charset=utf-8")
        elif self.path == "/api/models":
            self._send(200, json.dumps(list_models()), "application/json")
        elif self.path.startswith("/background."):  # the background picture
            name = os.path.basename(self.path)
            ctype = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                     "webp": "image/webp"}.get(name.rsplit(".", 1)[-1].lower())
            path = os.path.join(HERE, name)
            if ctype and os.path.exists(path):
                with open(path, "rb") as f:
                    self._send(200, f.read(), ctype)
            else:
                self._send(404, "not found", "text/plain")
        else:
            self._send(404, "not found", "text/plain")

    def do_POST(self):
        if self.path != "/api/generate":
            return self._send(404, "not found", "text/plain")
        try:
            req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            model = get_model(req["run_id"])
            ids = STATE["tok"].encode(req.get("prompt") or "\n")
            max_new = max(1, min(int(req.get("max_new_tokens", 120)), 600))
            temperature = max(0.0, float(req.get("temperature", 0.8)))
            top_k = int(req["top_k"]) if req.get("top_k") else None
            top_p = float(req["top_p"]) if req.get("top_p") and float(req["top_p"]) < 1 else None
            stop = bool(req.get("stop_at_blank_line"))
        except Exception as e:
            return self._send(400, json.dumps({"error": str(e)}), "application/json")

        self.send_response(200)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        with LOCK:
            try:
                for piece in stream_text(model, ids, max_new, temperature, top_k, top_p, stop):
                    self.wfile.write(piece.encode("utf-8"))
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass  # the user pressed Stop


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt_dir", default=os.path.join(ROOT, "checkpoints"))
    parser.add_argument("--tokenizer", default=os.path.join(ROOT, "tokenizer.json"))
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    STATE["ckpt_dir"] = args.ckpt_dir
    STATE["tok"] = BPETokenizer.load(args.tokenizer)
    names = [m["run_id"] for m in list_models()]
    print(f"models found: {', '.join(names) or 'none yet - train one with train.py first'}")
    print(f"open http://localhost:{args.port}   (Ctrl+C to stop)")
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
