"""A tiny simulated LLM server with continuous batching, for testing the harness
without a GPU.

It is NOT a model. It reproduces the *timing shape* of an engine like vLLM:
  - at most `max_num_seqs` sequences run at once (batch slots)
  - a newly admitted request first needs prefill: input_tokens / prefill_tps seconds,
    and prefill blocks the decode step for everybody (no chunked prefill)
  - every decode step emits one token for each running sequence and takes
    decode_base_ms + decode_per_seq_ms * running_sequences

With long inputs this makes "time before the first token" dominate under load,
which is the effect the analysis in docs/methodology.md is about.

    python -m mock_server.server --port 8001 --max-num-seqs 8 --prefill-tps 4000
"""
from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from dataclasses import dataclass, field

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse

CFG = {"max_num_seqs": 8, "prefill_tps": 4000.0, "decode_base_ms": 20.0, "decode_per_seq_ms": 2.0}


@dataclass
class Seq:
    input_tokens: int
    max_tokens: int
    out: asyncio.Queue = field(default_factory=asyncio.Queue)
    produced: int = 0


waiting: asyncio.Queue = None  # type: ignore[assignment]
running: list[Seq] = []


async def engine_loop() -> None:
    while True:
        # admit new sequences while there are free slots; prefill blocks the step
        prefill_tokens = 0
        while len(running) < CFG["max_num_seqs"] and not waiting.empty():
            s = waiting.get_nowait()
            running.append(s)
            prefill_tokens += s.input_tokens
        if prefill_tokens:
            await asyncio.sleep(prefill_tokens / CFG["prefill_tps"])
        if not running:
            await asyncio.sleep(0.002)
            continue
        await asyncio.sleep((CFG["decode_base_ms"] + CFG["decode_per_seq_ms"] * len(running)) / 1000)
        for s in list(running):
            s.produced += 1
            await s.out.put("tok ")
            if s.produced >= s.max_tokens:
                await s.out.put(None)
                running.remove(s)


app = FastAPI()


@app.on_event("startup")
async def _start() -> None:
    global waiting
    waiting = asyncio.Queue()
    asyncio.create_task(engine_loop())


@app.post("/v1/chat/completions")
async def chat(req: Request):
    body = await req.json()
    text = " ".join(m.get("content", "") for m in body.get("messages", []))
    input_tokens = max(1, int(len(text.split()) * 1.3))  # crude word->token estimate
    seq = Seq(input_tokens=input_tokens, max_tokens=int(body.get("max_tokens", 128)))
    await waiting.put(seq)
    rid = f"chatcmpl-{uuid.uuid4().hex[:12]}"

    async def stream():
        while True:
            tok = await seq.out.get()
            if tok is None:
                break
            chunk = {"id": rid, "object": "chat.completion.chunk", "created": int(time.time()),
                     "choices": [{"index": 0, "delta": {"content": tok}}]}
            yield f"data: {json.dumps(chunk)}\n\n"
        usage = {"id": rid, "choices": [], "usage": {"prompt_tokens": input_tokens,
                                                     "completion_tokens": seq.produced}}
        yield f"data: {json.dumps(usage)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--max-num-seqs", type=int, default=CFG["max_num_seqs"])
    ap.add_argument("--prefill-tps", type=float, default=CFG["prefill_tps"])
    ap.add_argument("--decode-base-ms", type=float, default=CFG["decode_base_ms"])
    ap.add_argument("--decode-per-seq-ms", type=float, default=CFG["decode_per_seq_ms"])
    a = ap.parse_args()
    CFG.update(max_num_seqs=a.max_num_seqs, prefill_tps=a.prefill_tps,
               decode_base_ms=a.decode_base_ms, decode_per_seq_ms=a.decode_per_seq_ms)
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
