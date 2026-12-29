#!/usr/bin/env python3
"""Minimal OpenAI-compatible ``/v1/chat/completions`` server backed by HF transformers.

Used to host the open-weight outer-loop agent (e.g. Qwen2.5-7B-Instruct) on one GPU
without vLLM. Greedy decoding when ``temperature == 0``. Requests are serialized.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--served-name", default="qwen7b")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=torch.bfloat16).cuda().eval()
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a):  # noqa: ANN002
            pass

        def _send(self, code: int, obj: dict) -> None:
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802
            self._send(200, {"data": [{"id": args.served_name, "object": "model"}]})

        def do_POST(self):  # noqa: N802
            if not self.path.endswith("/chat/completions"):
                self._send(404, {"error": "not found"})
                return
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            prompt = tok.apply_chat_template(req["messages"], tokenize=False, add_generation_prompt=True)
            ids = tok(prompt, return_tensors="pt").to("cuda")
            temp = float(req.get("temperature", 0.0))
            gen_kw = {"max_new_tokens": int(req.get("max_tokens", 256)), "pad_token_id": tok.eos_token_id}
            gen_kw.update({"do_sample": True, "temperature": temp} if temp > 0 else {"do_sample": False})
            with lock, torch.no_grad():
                out = model.generate(**ids, **gen_kw)
            new = out[0, ids["input_ids"].shape[1]:]
            text = tok.decode(new, skip_special_tokens=True)
            pt, ct = int(ids["input_ids"].shape[1]), int(new.shape[0])
            self._send(200, {
                "id": f"chatcmpl-{time.time_ns()}", "object": "chat.completion", "model": args.served_name,
                "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": pt, "completion_tokens": ct, "total_tokens": pt + ct},
            })

    print(f"serving {args.model} as {args.served_name} on :{args.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
