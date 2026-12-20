#!/usr/bin/env python3
"""Slot trim test: an idle slot's K/V gives way to one that needs the VRAM.

--kv-grow: the initial reserve is 16384 cells and a step is 8192.  Two ~30K prompts grow the two slots to
32768 cells; a third, ~80K prompt then needs 81920 in a slot, so it must take an idle slot's cells back -
the trim's hysteresis (floor + 2 steps = 32768) allows exactly that.  Bursts (a big prompt + a small one 0.5 s later) force the big
one through a batch slot.  After two such bursts both slots hold big conversations; a third burst needs
room and must reclaim the idle one - "slot N K/V trimmed to ...".  The trimmed conversation is parked
first, so a follow-up on it must still answer.
"""
import json, os, re, subprocess, sys, threading, time, urllib.request

BASE = os.environ.get("STRATA_ROOT", "/home/ian/.local/opt/strata")   # a source checkout (terminal/serve, build-q4lite)
WORK = "/tmp/elastic-kv-trim"
# The server config under test (a JSON with exe/args/tokenizer): the triplet preset by default.
CFG = os.environ.get("STRATA_SERVER_CONFIG", os.path.expanduser(
    "~/.config/strata/servers/strata-qwen4-35b-a3b-radixark-nvfp4-triplet.json"))

BIG = ["The quick brown fox jumps over the lazy dog. " * 2700,          # ~30K: grows a slot to 32768 cells
       "A journey through the mountains begins with a single step. " * 2700,   # ~30K: the other slot, 32768
       "Numbers, then a list of the first twenty primes, in words: " * 7000]   # ~80K: needs 81920, so it must
                                                                               # reclaim an idle slot's 32768
SMALL = "Reply with exactly: OK"

def post(port, payload, out, key):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=1800) as r:
            out[key] = json.loads(r.read().decode())
    except Exception as e:  # noqa: BLE001
        out[key] = {"error": str(e)}

def msg(t, n=64):
    return {"temperature": 0, "stream": False, "max_tokens": n,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "user", "content": t}]}

def burst(port, prompt, out, key, delay=0.5):
    t = threading.Thread(target=post, args=(port, msg(prompt), out, key)); t.start()
    time.sleep(delay)
    t2 = threading.Thread(target=post, args=(port, msg(SMALL, 8), out, key + "_small")); t2.start()
    t.join(); t2.join()

def main():
    os.makedirs(WORK, exist_ok=True)
    cfg = json.load(open(CFG))
    a = list(cfg["args"])
    def setf(f, v):
        if f in a: a[a.index(f) + 1] = v
        else: a.extend([f, v])
    setf("--max-context", "131072")
    setf("--slot-context", "131072,131072")
    setf("--batch", "2")
    setf("--expert-cache", "9500")
    setf("--vram-reserve-mib", "256")
    if os.environ.get("NO_GROW") != "1": a.append("--kv-grow")
    tag = "baseline" if os.environ.get("NO_GROW") == "1" else "grow"
    if os.environ.get("EXE"): cfg["exe"] = os.environ["EXE"]
    if os.environ.get("KVG_TRACE"): cfg["env"] = {**(cfg.get("env") or {}), "STRATA_KVG_TRACE": "1"}
    cfg["args"], cfg["port"], cfg["log"] = a, 12321, f"{WORK}/trim-{tag}.log"
    json.dump(cfg, open(f"{WORK}/trim.json", "w"), indent=1)
    open(f"{WORK}/trim-{tag}.log", "w").close()   # the server appends: keep this run's log alone for the checks
    srv = subprocess.Popen([f"{BASE}/terminal/.venv/bin/python", f"{BASE}/terminal/serve/server.py",
                            "--engine", "strata", "--config", f"{WORK}/trim.json", "--port", "12321"],
                           cwd=f"{BASE}/terminal", stdout=open(f"{WORK}/trim.server.log", "w"),
                           stderr=subprocess.STDOUT, start_new_session=True)
    out = {}
    try:
        for _ in range(900):
            time.sleep(1)
            try:
                urllib.request.urlopen("http://127.0.0.1:12321/health", timeout=2).read(); break
            except Exception:  # noqa: BLE001
                if srv.poll() is not None: print("!!! server died"); return 1
        else:
            print("!!! not ready"); return 1
        print("=== ready", flush=True)
        for i, p in enumerate(BIG):
            burst(12321, p, out, f"big{i}")
            print(f"=== burst {i} done", flush=True)
        # a follow-up on the first conversation: its slot may have been trimmed (parked first)
        follow = BIG[0] + "\n\nReply with exactly: OK"
        post(12321, msg(follow, 24), out, "follow")
        print("=== follow-up done", flush=True)
    finally:
        json.dump(out, open(f"{WORK}/responses.json", "w"), indent=1)
        srv.terminate()
        try: srv.wait(timeout=120)
        except subprocess.TimeoutExpired: srv.kill()

    log = open(f"{WORK}/trim-{tag}.log", errors="replace").read()
    def count(pat): return len(re.findall(pat, log))
    trims = re.findall(r"strata: slot (\d+) K/V trimmed to (\d+) cells \((\d+) chunks freed, (\d+) slots back", log)
    grows = re.findall(r"K/V grown to (\d+) cells \[slot\]", log)
    bad = [p for p in ("illegal memory access", "ERR the K/V cannot grow", "the K/V could not grow",
                       "device index outside", "invalid indexer", "stack smashing", "residency table upload failed")
           if re.search(re.escape(p), log, re.I)]
    def body(v):
        try: return v["choices"][0]["message"].get("content") or ""
        except Exception: return ""
    answers = {k: body(v) for k, v in out.items()}
    print("\n--- results")
    print(f"  slot growths: {grows}")
    print(f"  slot trims:   {trims}")
    print(f"  faults:       {bad if bad else 'none'}")
    for k, v in out.items():
        fin = (v.get("choices", [{}])[0].get("finish_reason") if "choices" in v else str(v)[:80])
        print(f"  {k:12s} finish={fin} {answers[k][:80]!r}" if answers[k] else f"  {k:12s} finish={fin} ERR={(v.get('error') or v)[:100]!r}")
    ok = bool(trims) and not bad and all(a and not a.startswith("<none>") for a in answers.values())
    print(f"\nTRIM TEST: {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
