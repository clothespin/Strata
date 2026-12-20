#!/usr/bin/env python3
"""Decisive A/B: elastic slot pools vs streaming slot pools, with the expert cache PINNED equal.

The expert cache's size decides which experts are resident, and a CPU-computed expert and a VRAM one
round differently, so a size difference alone changes greedy text (measured: autos of 9814 vs 10098
slots gave different answers).  Every variant here passes --expert-cache 9500, so residency matches and
the only difference is the slot state's memory: mode 1 streaming (baseline) vs mode 0 elastic pools
(mode 0 is what --kv-grow makes a slot).

Variants (all --batch 2, --spec 8, --kv k8v4, cache 9500):
  stream        no --kv-grow                     slots stream with a ~1 GiB pinned host copy each
  elastic       --kv-grow                        slots are elastic pools, grown on demand (16384 to start)
  elastic_full  --kv-grow, STRATA_KV_GROW_INIT=131072   same pools, fully mapped at boot (no growth)
A burst forces the 27K prompt through a slot; the 4K request runs beside it.
"""
import json, os, subprocess, sys, threading, time, urllib.request

BASE = os.environ.get("STRATA_ROOT", "/home/ian/.local/opt/strata")   # a source checkout (terminal/serve, build-q4lite)
WORK = "/tmp/elastic-kv-ab"
# The server config under test (a JSON with exe/args/tokenizer): the triplet preset by default.
CFG = os.environ.get("STRATA_SERVER_CONFIG", os.path.expanduser(
    "~/.config/strata/servers/strata-qwen4-35b-a3b-radixark-nvfp4-triplet.json"))
CACHE = "9500"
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

def run(name, port, extra, env=None, reserve="1024"):
    cfg = json.load(open(CFG))
    a = list(cfg["args"])
    def setf(f, v):
        if f in a: a[a.index(f) + 1] = v
        else: a.extend([f, v])
    setf("--max-context", "131072")
    setf("--slot-context", "131072,131072")
    setf("--batch", "2")
    setf("--expert-cache", CACHE)
    setf("--vram-reserve-mib", reserve)
    a.extend(extra)
    cfg["args"], cfg["port"], cfg["log"] = a, port, f"{WORK}/{name}.log"
    json.dump(cfg, open(f"{WORK}/{name}.json", "w"), indent=1)
    e = dict(os.environ); e.update(env or {})
    srv = subprocess.Popen([f"{BASE}/terminal/.venv/bin/python", f"{BASE}/terminal/serve/server.py",
                            "--engine", "strata", "--config", f"{WORK}/{name}.json", "--port", str(port)],
                           cwd=f"{BASE}/terminal", stdout=open(f"{WORK}/{name}.server.log", "w"),
                           stderr=subprocess.STDOUT, start_new_session=True, env=e)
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
        time.sleep(0.5)
        t2 = threading.Thread(target=post, args=(port, msg(P4K, 48), out, "b")); t2.start()
        t.join(); t2.join()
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
    res["stream"]       = run("stream",       12311, [], reserve="256")
    res["elastic_full"] = run("elastic_full", 12313, ["--kv-grow"], {"STRATA_KV_GROW_INIT": "131072"}, reserve="256")
    print()
    for k, v in res.items():
        print(f"--- {k}\n  A(27K): {txt(v['a'])[:220]!r}\n  B(4K):  {txt(v['b'])[:160]!r}")
    s, e, f = txt(res["stream"]["a"]), "", txt(res["elastic_full"]["a"])
    sb, eb, fb = txt(res["stream"]["b"]), "", txt(res["elastic_full"]["b"])
    print(f"\n27K: stream==elastic_full {s == f}")
    print(f" 4K: stream==elastic_full {sb == fb}")
    print("\n--- what each run used ---")
    for k in res:
        log = open(f"{WORK}/{k}.log", errors="replace").read()
        grow = len(__import__("re").findall(r"K/V grown to .* \[slot\]", log))
        pinned = "slots' K/V takes" in log
        print(f"  {k:13s} gave_way={'gave way' in log} slot1={'slot 1 takes' in log} growth_lines={grow} pinned_slots={pinned}")
    return 0

if __name__ == "__main__":
    sys.exit(main())
