#!/usr/bin/env python3
"""Parallel elastic KV smoke test: --kv-grow with --batch.

The server sends a request that is ALONE on the solo path (GEN) and only reaches a batch slot (BGEN) when
another request arrives meanwhile or while one runs.  So this fires a concurrent burst: the 30K-token prompt
first, then two more 0.5 s later.  That is what exercises the per-slot elastic K/V + indexer pools and the
four growth hooks (rd window, continuation copy_to_slot, give_way, co-read).

Thinking is off (chat_template_kwargs.enable_thinking=false) so greedy answers are short and comparable.

Three runs: elastic (--kv-grow), baseline, baseline again (the determinism reference: if the two baselines
differ, token equality is not a usable oracle on this build and only the fault/growth checks count).
"""
import json, os, re, subprocess, sys, threading, time, urllib.request

BASE = os.environ.get("STRATA_ROOT", "/home/ian/.local/opt/strata")   # a source checkout (terminal/serve, build-q4lite)
WORK = "/tmp/elastic-kv-smoke"
# The server config under test (a JSON with exe/args/tokenizer): the triplet preset by default.
CFG = os.environ.get("STRATA_SERVER_CONFIG", os.path.expanduser(
    "~/.config/strata/servers/strata-qwen4-35b-a3b-radixark-nvfp4-triplet.json"))

P30K = "The quick brown fox jumps over the lazy dog. " * 2700   # ~30K tokens: past the 16384-cell initial reserve
P12K = "A journey through the mountains begins with a single step. " * 1000   # ~12K
P4K = "Numbers, then a list of the first twenty primes: " * 260   # ~4K

def post(port, payload, out, key):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1200) as r:
            out[key] = json.loads(r.read().decode())
    except Exception as e:   # noqa: BLE001
        out[key] = {"error": str(e)}

def msg(text, max_tokens):
    return {"temperature": 0, "stream": False, "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": text}]}

def run(name, extra, port):
    cfg = json.load(open(CFG))
    a = list(cfg["args"])
    def setf(flag, val):
        if flag in a: a[a.index(flag) + 1] = val
        else: a.extend([flag, val])
    setf("--max-context", "131072")
    setf("--slot-context", "131072,131072")
    setf("--batch", "2")
    a.extend(extra)
    cfg["args"] = a
    cfg["port"] = port
    cfg["log"] = f"{WORK}/{name}.log"
    json.dump(cfg, open(f"{WORK}/{name}.json", "w"), indent=1)

    srv = subprocess.Popen([f"{BASE}/terminal/.venv/bin/python", f"{BASE}/terminal/serve/server.py",
                            "--engine", "strata", "--config", f"{WORK}/{name}.json", "--port", str(port)],
                           cwd=f"{BASE}/terminal", stdout=open(f"{WORK}/{name}.server.log", "w"),
                           stderr=subprocess.STDOUT, start_new_session=True)
    try:
        for _ in range(900):
            time.sleep(1)
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).read()
                break
            except Exception:  # noqa: BLE001
                if srv.poll() is not None:
                    print(f"!!! {name}: server died early"); return None
        else:
            print(f"!!! {name}: not ready in 15 min"); return None
        print(f"=== {name}: ready", flush=True)

        out = {}
        # a solo request, then a concurrent burst that forces the solo one into a slot (or the others into slots)
        t30 = threading.Thread(target=post, args=(port, msg(P30K, 48), out, "a"))
        t30.start(); time.sleep(0.5)
        t12 = threading.Thread(target=post, args=(port, msg(P12K, 48), out, "b"))
        t4 = threading.Thread(target=post, args=(port, msg(P4K, 48), out, "c"))
        t12.start(); t4.start()
        for t in (t30, t12, t4): t.join()
        print(f"=== {name}: burst done", flush=True)

        # the parked conversations come back: this restores an (elastic) slot's snapshot
        follow = P30K + "\n\nReply with exactly: OK"
        out["d"] = None
        th = threading.Thread(target=post, args=(port, msg(follow, 24), out, "d"))
        th.start(); th.join()
        print(f"=== {name}: follow-up done", flush=True)
        json.dump(out, open(f"{WORK}/{name}-resp.json", "w"), indent=1)
        return out
    finally:
        srv.terminate()
        try: srv.wait(timeout=120)
        except subprocess.TimeoutExpired: srv.kill()

def text(r):
    try: return (r["choices"][0]["message"].get("content") or "") + "|" + (r["choices"][0]["message"].get("reasoning_content") or "")
    except Exception: return f"<no answer: {str(r)[:120]}>"

def main():
    os.makedirs(WORK, exist_ok=True)
    ports = {"elastic": 12291, "baseline": 12292, "baseline2": 12293}
    runs = {"elastic": ["--kv-grow"], "baseline": [], "baseline2": []}
    res = {}
    for i, (name, extra) in enumerate(runs.items()):
        res[name] = run(name, extra, ports[name])
        if res[name] is None:
            print(f"!!! {name}: no result; stopping"); return 1

    print("\n=== comparisons (greedy, thinking off) ===")
    keys = ["a", "b", "c", "d"]
    labels = {"a": "30K burst", "b": "12K burst", "c": "4K burst", "d": "30K follow-up (park/restore)"}
    diff_ab = diff_bb = 0
    for k in keys:
        e, b, b2 = text(res["elastic"][k]), text(res["baseline"][k]), text(res["baseline2"][k])
        same_ab, same_bb = e == b, b == b2
        diff_ab += not same_ab; diff_bb += not same_bb
        print(f"  {labels[k]:38s} elastic==baseline: {'yes' if same_ab else 'NO'}   baseline==baseline2: {'yes' if same_bb else 'NO'}")
        if not same_ab: print(f"      elastic {e[:90]!r}\n      baseline {b[:90]!r}")

    print("\n=== engine log checks (elastic run) ===")
    log = open(f"{WORK}/elastic.log", errors="replace").read()
    bad = [p for p in ("illegal memory access", "an illegal memory access was encountered", "out of memory",
                       "invalid indexer running-state target", "device index outside its allocation",
                       "invalid K/V extent", "conversation swap: unsupported", "ERR the K/V cannot grow",
                       "moving experts for the K/V failed", "the residency table upload failed")
           if re.search(re.escape(p), log, re.I)]
    print(f"  boot line: {'yes' if 'kv-grow (--batch)' in log else 'MISSING'}")
    print(f"  slot growth lines: {len(re.findall(r'K/V grown to .* \\[slot\\]', log))}")
    print(f"  slot BGEN admission: {'yes' if re.search(r'\\bBGEN\\b|batch: ', log) else 'no line'}")
    print(f"  parked snapshots: {len(re.findall(r'parked \\d+ tokens', log))}")
    print(f"  fault patterns: {bad if bad else 'none'}")
    pinned = "PRESENT (mode 1!)" if "slots' K/V takes" in log else "absent (mode 0)"
    print(f"  pinned-RAM line for slots: {pinned}")
    print(f"\nlogs and responses in {WORK}")
    return 0 if not bad else 1

if __name__ == "__main__":
    sys.exit(main())
