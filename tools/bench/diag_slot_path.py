#!/usr/bin/env python3
"""Discriminator: is the elastic slot path or the streaming slot path the outlier?

Three runs, same 27K prompt, greedy, thinking off:
  solo     --batch 0 (no slots at all: the ground truth
  stream   --batch 2, no --kv-grow   (slots stream, mode 1 with a host copy)
  elastic  --batch 2, --kv-grow      (slots are mode 0, per-slot elastic pools)
Each of stream/elastic fires a concurrent 4K request so the 27K one is forced through a slot.
"""
import json, os, subprocess, sys, threading, time, urllib.request

BASE = os.environ.get("STRATA_ROOT", "/home/ian/.local/opt/strata")   # a source checkout (terminal/serve, build-q4lite)
WORK = "/tmp/elastic-kv-diag"
# The server config under test (a JSON with exe/args/tokenizer): the triplet preset by default.
CFG = os.environ.get("STRATA_SERVER_CONFIG", os.path.expanduser(
    "~/.config/strata/servers/strata-qwen4-35b-a3b-radixark-nvfp4-triplet.json"))
P30K = "The quick brown fox jumps over the lazy dog. " * 2700
P4K = "Numbers, then a list of the first twenty primes: " * 260

def post(port, payload, out, key):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            out[key] = json.loads(r.read().decode())
    except Exception as e:  # noqa: BLE001
        out[key] = {"error": str(e)}

def msg(t, n):
    return {"temperature": 0, "stream": False, "max_tokens": n,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": t}]}

def run(name, port, batch, extra):
    cfg = json.load(open(CFG))
    a = list(cfg["args"])
    def setf(f, v):
        if f in a: a[a.index(f) + 1] = v
        else: a.extend([f, v])
    setf("--max-context", "131072")
    setf("--slot-context", "131072,131072")
    setf("--batch", str(batch))
    a.extend(extra)
    cfg["args"], cfg["port"], cfg["log"] = a, port, f"{WORK}/{name}.log"
    json.dump(cfg, open(f"{WORK}/{name}.json", "w"), indent=1)
    srv = subprocess.Popen([f"{BASE}/terminal/.venv/bin/python", f"{BASE}/terminal/serve/server.py",
                            "--engine", "strata", "--config", f"{WORK}/{name}.json", "--port", str(port)],
                           cwd=f"{BASE}/terminal", stdout=open(f"{WORK}/{name}.server.log", "w"),
                           stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(900):
            time.sleep(1)
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read(); break
            except Exception:  # noqa: BLE001
                if srv.poll() is not None: print(f"!!! {name} died"); return None
        else:
            print(f"!!! {name} not ready"); return None
        out = {}
        t = threading.Thread(target=post, args=(port, msg(P30K, 48), out, "a")); t.start()
        if batch > 0:
            time.sleep(0.5)
            t2 = threading.Thread(target=post, args=(port, msg(P4K, 48), out, "b")); t2.start()
        t.join()
        if batch > 0: t2.join()
        json.dump(out, open(f"{WORK}/{name}-resp.json", "w"), indent=1)
        print(f"=== {name}: done", flush=True)
        return out
    finally:
        srv.terminate()
        try: srv.wait(timeout=120)
        except subprocess.TimeoutExpired: srv.kill()

def txt(r):
    try: return r["choices"][0]["message"].get("content") or ""
    except Exception: return f"<none: {str(r)[:100]}>"

def main():
    os.makedirs(WORK, exist_ok=True)
    res = {}
    res["solo"]    = run("solo",    12301, 0, [])
    res["stream"]  = run("stream",  12302, 2, [])
    res["elastic"] = run("elastic", 12303, 2, ["--kv-grow"])
    print()
    for k in ("solo", "stream", "elastic"):
        print(f"--- {k}\n{txt(res[k]['a'])[:300]!r}")
    s, b, e = txt(res["solo"]["a"]), txt(res["stream"]["a"]), txt(res["elastic"]["a"])
    print(f"\nsolo==stream: {s == b}   solo==elastic: {s == e}   stream==elastic: {b == e}")
    print("\n--- what each run used ---")
    for k in ("solo", "stream", "elastic"):
        log = open(f"{WORK}/{k}.log", errors="replace").read()
        give = "gave way" in log
        slot1 = "slot 1 takes" in log
        grow = "K/V grown to" in log
        pin = "slots' K/V takes" in log
        print(f"  {k:8s} give_way={give} slot1={slot1} growth={grow} pinned_slots={pin}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
