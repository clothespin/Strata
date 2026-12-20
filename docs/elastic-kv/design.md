# Parallel elastic KV for batch slots — design (IMPLEMENTED, build-verified, token-parity validated)

## Goal
Make per-slot KV + QSA indexer (ix) pools VMM-backed in the serve path (`--batch 3`): each slot
reserves a virtual address range sized for its max context but commits physical 2 MiB chunks only
as its conversation actually grows. Chunks come from the expert cache's existing eviction path
(coldest experts → pinned RAM), same provider as the batch==0 elastic path and the q4lite reference.

Today's cost: `--slot-context 1048576` × 3 slots → ~5.50 GiB/slot pre-committed (~5.09 GiB of it
ix pools), ~90% of which no conversation ever reaches.

## Verified facts (lane 3 + prior session analysis)

- **VmmRange already exists in core** — `engine/include/strata/core/vmm.hpp` (+ `vmm.cpp`):
  `reserve(bytes)` / `map_range(lo, hi, take)` / `unmap(i)` / `handle(i)`, 2 MiB granularity,
  addresses never move (captured graphs stay valid), `vmm_chunk_new/free`, `vmm_available()`.
  The `take` callback returns a driver handle or 0 (→ fresh `vmm_chunk_new`).
- **Reference implementation** — `engine/src/q4lite/q4_kv_elastic.cu` (171 lines):
  - `init(pools, init_cells)`: reserve each pool's full range (`full + extra` bytes), map initial chunks.
  - `ensure(cells)`: delta chunks across pools; first from free card memory keeping 1 GiB spare
    (`kDriverKeepBytes`), remainder from `ChunkPool::take`; `map_range` per pool; memset when the
    pool has `extra` (scales); `cudaDeviceSynchronize`; log.
  - `shrink_to_initial()`: unmap above init_chunks, `src_->give(back)` or free.
    (HIP-only caveats — WDDM/ROCm remap faults — irrelevant on CUDA sm_89.)
  - Pool shape: `{per_cell, full, extra}` — bytes per position, bytes for max positions, extra.
- **ChunkPool interface** — `engine/src/q4lite/q4_elastic.hpp`: `take(n, handles_out)` / `give(chunks)`;
  `ElasticExperts` implements it by evicting the coldest mapped expert chunks (copy → pinned arena,
  table entry repointed, chunk remapped under KV).
- **Serve path today** — slots are `strata::core::SessionState`, cudaMalloc'd + `session_init` around
  `generate.cpp:9030-9050`, sized `session_bytes(g, slot_cells(b), K, lo, hi)`.
- **Core elastic path exists but gated**: `qsa_set_kv_elastic` (`layer.cpp:~723`), global `g_pools`,
  `qsa_kv_elastic_grow/shrink/tail`, `ExpertCache::set_vmm` (`expert_cache.cpp:~600`); serve gate
  requires `o.batch == 0` (~`generate.cpp:8556`, "the batch slots carve their own K/V").
- **Run config** — `~/.config/strata/servers/strata-qwen4-35b-a3b-radixark-nvfp4-triplet.json`:
  `--slot-context 1048576,1048576,1048576` (user_args), `--kv-resident 32768`, `--kv k8v4`,
  `--expert-cache auto`, `--vram-reserve-mib 1024`, parallel 3, env `STRATA_ARENA_PIN_GIB=20`,
  `STRATA_BATCH_GRAPH_UPDATE=1`. Engine exe: `build-q4lite/strata`.
- **CORRECTION — real VRAM attribution (boot log 2026-12-09, `--kv int8`, `--kv-resident 32768`,
  `--slot-context 524288,262144,262144`, `--batch 3`)**: the earlier "~5.5 GiB/slot, 5.09 GiB ix"
  figure was wrong (it conflated the 5.16 GiB/slot **pinned RAM** streaming KV with VRAM). Log:
  - 3 slot sessions: **2.69 GiB VRAM total** (~0.9 GiB/slot). Breakdown (formulas, lane 1):
    ix pools ~1.25 GiB (linear in slot-context, always fully resident — the elastic prize);
    KV resident pools ~0.47 GiB (int8, capped at 32K cells by streaming); GDN ~0.19 GiB;
    RoPE/scratch/page-tables ~0.7 GiB.
  - Pinned RAM: **5.16 GiB per slot** (streaming KV host side); 3 slots ≈ 15.5 GiB of the pin.
  - KV streams (mode 1): "the KV streams (--kv-resident), so attention keeps one launch per row".
  - Expert cache: 13.82 GiB, 8387 slots; prompt path borrows 1511 slots (2.49 GiB).
- **Elastic win (this config)**: (1) ix commits on demand → ~1.2 GiB VRAM back to the expert cache;
  (2) mapped-cell mode 0 replaces streaming → the 5.16 GiB/slot pinned RAM and the per-row stream
  launches go away, VRAM commit follows each conversation; expert-cache coverage rises with both.
- **Build** — `ninja -C build-q4lite strata` (Release, sm_89, source dir = `engine/`, current).
- **Test path** — llama-swap (`~/.config/llama-swap/config.yaml`) → `terminal/serve/server.py` →
  engine. Engine has no standalone HTTP port; test = back up JSON, edit args, restart, curl
  `:12228/v1/chat/completions` + `/health`, restore. Cannot run a second engine instance alongside
  the live server (VRAM full).

## Pending lane 1 — slot-side allocation map (agent)
- [ ] SessionState buffer table (every buffer, size formula, cell-scaling?)
- [ ] ix pool location + sizing rule (inside SessionState? linear in slot-context?)
- [ ] slot_cells(b) + split_at / multi-GPU (lo, hi) partitioning
- [ ] primary-session allocation vs slot allocation
- [ ] slot free/evict path; can slot context grow at runtime today?
- [ ] VMM helpers already in core beyond vmm.hpp?

## Lane 2 findings — core elastic map (DONE, see lane2-elastic-side.md)

- **`g_pools` is process-global, single-device, no selector**: `layer.cpp:643` (file-local registry);
  every op (`_cells/_need/_grow/_shrink/_tail`) iterates ALL pools; `_cells` = min across pools.
- **HARD BREAK for slots**: `qsa_kv_elastic_shrink` unmaps past-target chunks in EVERY pool — a trim
  for slot A would unmap live K/V of slots B/C mid-decode → illegal memory access. Grow also
  over-maps every slot's pools (wrong accounting, not corruption).
- **Grow chain (primary path, works today)**: request admission → `kvg_ensure(cells, quiesce)`
  (`generate.cpp:12930`) → `kv_grow_target` (step 8192) → `qsa_kv_elastic_need` → evict expert-cache
  slots `[kvg.lo, kvg.top)` down to `kvg.floor` (Q4S floor = max(128, slots/4)), experts marked
  `kNotResident` (blobs stay in host RAM; CPU computes them like a miss), whole chunks unmapped into
  `kvg.spare` → `qsa_kv_elastic_grow(target, grow_take)`; `grow_take` pops spare or returns 0 →
  fresh `vmm_chunk_new()`. Fallback: `conversation_park_vram_release_all()` then one retry.
  Shrink: `kvg_trim` at request end gives chunks back, cache refills hottest-first.
- **Elastic requires `kv_plan` mode 0** (whole K/V in VRAM, no streaming/host copy): the
  `--kv-resident <= 0` gate enforces it. Streaming (mode 1) / ring (mode 2) never go elastic.
  → slot elastic design must run slots at kv_resident=0 + elastic (mapped cells replace resident cells).
- **Expert cache never self-evicts** (`expert_cache.hpp:111,158`); all K/V-driven eviction lives in
  `kvg_ensure`. `ExpertCache::set_vmm` makes the cache arena one VmmRange (chunks mapped at open)
  so `kvg_ensure` can unmap individual chunks.
- **Gate verbatim** (`generate.cpp:8552-8557`): `asked && !multi_gpu && kv_resident <= 0 &&
  !expert_profile.empty() && !resident_cpu_experts && expert_cache != 0 && !remote && vmm_available()
  && batch == 0 && !vram_elastic && peer_device < 0`. Our config violates: multi_gpu, kv_resident
  (32768), batch (3). Sibling gates repeat batch==0: `g_kv_lend` (:8574), serve read (:23431).
- **Why batch is excluded**: slots are whole separate `SessionState`s, cudaMalloc'd via
  `session_bytes`/`session_init` (`generate.cpp:9032-9038`); with elastic off, `qsa_state_bytes`
  includes the full K/V pool and `qsa_state_init` carves pools from the arena — fully resident per slot.

## Lane 1 findings — slot-side map (DONE, see lane1-slot-side.md)

- **SessionState = one contiguous cudaMalloc arena per slot** (`session_bytes` prices it,
  `session.cpp:55-81`; `session_init` carves, `session.cpp:83-165`). Buffers: gdn scratch, gdn_state
  (~63 MiB), QSA arena (KV pools + ix + page tables + RoPE), qsa_bufs, moe/block arenas, ple_hist
  (last four fixed-size).
- **KV pools**: `kv_pool_bytes` (`layer.cpp:815-822`) — fp16/int8/K8V4-hybrid formulas; linear in
  cells. **ix (`idx_pooled`)**: `(cells/idx_block + 2) × idx_dim × 4` (`layer.cpp:799,955`) —
  linear in cells, lives INSIDE the session arena, always fully resident today.
- **`slot_cells(b)`** = `o.slot_context[b]` else max_context (`generate.cpp:8863`); layers partition
  across GPUs via split_at lo/hi, cells don't — every stage carves full slot_cells for its layers.
- **Slots are carved once at boot, never freed**; context fixed at boot; "grow" hands the
  conversation to a larger slot (`slot_end`, `generate.cpp:8875`). SessionState doesn't store the
  arena base (can't free it) — change site if in-place slot growth is ever wanted (optional).
- **The core elastic branch already chunk-aligns inside one VmmRange** (`layer.cpp:891-903`) — the
  pattern to extend: cover ix too, and make pools per-slot groupable.
- **Change sites**: (1) slot carve `generate.cpp:9033-9038`; (2) pricing `session.cpp:55-81`;
  (3) `layer.cpp:845-958` elastic branch → ix + per-slot pools; (4) gate `generate.cpp:8553-8583`
  + grow path `:12929-13084`; (5) lifecycle/base-pointer (optional).

## Design decisions (refined by lanes 1+2; FINAL pending impl review)

Backbone = lane 2's minimal change list, extended to slots:

1. **Pool-group selector in core** (`layer.cpp:728-786`): `qsa_kv_elastic_grow/shrink/need/cells`
   bounded to a group (set of pool indices or owner tag); all-pools versions remain for the
   primary path. Owner tag on `ElasticPool` (slot id) set at `layer.cpp:918-919`.
2. **Per-slot `KvGrow` state** in `generate.cpp`: `cells/lo/top/floor/spare` (`:12872-12880`)
   become per-slot; `kvg_ensure`/`kvg_trim` take the slot id.
3. **Disjoint cache loan windows**: per-slot `[lo, top)` slices must not overlap; floor split so
   aggregate eviction never goes below the Q4S 25%/128 rule. One global `spare` list is fine
   (chunks are fungible) but give-up scans must not double-give.
4. **Quiesce across ALL active slots** before any grow/shrink (memset + D2D swaps can't run under
   concurrent decode). Mitigation for latency: grow at slot-request admission (prefill time,
   quiesce is cheap then) with a LARGE slot step (e.g. 32K cells, not 8192) so mid-decode
   quiesces are rare; mid-decode growth hook analogous to the adaptive-window call (`:26187`).
5. **Slots run kv_resident=0 + elastic**: mapped cells replace resident cells (no streaming host
   copy); VA range = `slot_cells` (1M), physical commit = what the conversation reaches.
6. **ix pools get the same treatment** (lane 1 confirmed: ix is inside the session arena, linear
   in cells, ~1.25 GiB of the 2.69 GiB slots total — the largest single elastic win). Extend the
   elastic branch (`layer.cpp:885-921`) to `idx_pooled` (`layer.cpp:955`).
7. **Gating**: opt-in per AGENTS.md — extend `--kv-grow` to batch (drop `batch == 0` from the gate
   once 1-5 land; keep `!vram_elastic`), default off = today byte-identical. Relax gates at
   `:8556, 8574, 23431` only after the group selector exists.
8. **Graph validity**: VmmRange addresses never move; maps happen between forwards on a quiet
   stream (q4lite pattern). `STRATA_BATCH_GRAPH_UPDATE=1` interplay to verify during impl.
9. **Generality (user requirement — pattern will be reused on other models)**: all sizing stays
   formula-driven from `QsaShapes` (no model/triplet constants); mechanism is geometry-agnostic;
   opt-in gate (extend `--kv-grow` to batch, default off = today byte-identical); document in
   `docs/DETAILS.md` per AGENTS.md.
10. **Streaming mode 1 goes away under slot elastic**: slots run mode 0 + mapped cells (VA =
    slot_context, physical = mapped). The pinned-RAM host copy (`layer.cpp:977`, mode != 0 only)
    and the per-row stream launches drop for slots; `--kv-resident` becomes irrelevant when slot
    elastic is on (the gate keeps `kv_resident <= 0` semantics: elastic replaces streaming).

## Implementation status (2026-12-12)

**DONE, both build trees compile clean** (`build/cuda-q4lite` LOOP=OFF and production
`build-q4lite` LOOP=ON). 5 files, +147/-47. What landed, and where it refines the decisions above:

- **Owner-tagged pools** (#1): `ElasticPool::owner` (slot b -> b+1; -1 = primary). All five elastic
  ops (`cells/need/grow/shrink/tail`) take `owner = -1` default -> primary path byte-identical.
  New `qsa_kv_elastic_pools(owner)` for diagnostics/gating.
- **ix rides the pool** (#6): for `slot_owner >= 1` the indexer is the pool's LAST array
  (`page_size/idx_block` rows x `idx_dim` x 4 per page slot; page_size=4=idx_block here, so KV and
  ix grow in lockstep, one grow call). `QsaState::idx_elastic` marks it; `qsa_state_zero` zeroes
  only the mapped ix rows (`live_slots * rows_per_slot`). Snapshot/park path needed NO changes
  (`idx_pooled_allocation_bytes` = full range bytes; image <= full always).
- **Mode 0 forced for slots** (#5/#10, REFINED): production slots run mode 1 today (ring=0 default
  + `--kv-resident 32768`) — each holds a ~5.16 GiB PINNED host copy at 1M cells. `slot_owner >= 1`
  forces `ring_cells = -1` in `qsa_state_init` -> mode 0 -> no host copy, no stream map: the pinned
  RAM goes to ZERO for slots. The gate SEPARATES `slot_on` from `on` (primary): production keeps
  `--kv-resident 32768` streaming for the primary session; `qsa_set_kv_elastic(on || slot_on, ...)`.
  #10's "gate keeps kv_resident <= 0" is superseded: the slot gate does NOT require it.
- **Growth hooks** (#4, REFINED — admission-time, four sites, all `adapt_quiesce`, all grow-only):
  1. `rd` window admission (~22120): `n + admit_max_new + 64` for slot b.
  2. Continuation `copy_to_slot` (~26886): `live.size() + admit_max_new + 64` for admit_slot.
  3. `give_way` prefix read (~24068): `q + 256` for the idle slot.
  4. Co-read before `run_multi` (~23912): `c->ids.size() + 256` per used slot.
  Mid-decode growth hooks were NOT added: a slot's conversation only grows via these four paths
  (prompt reads + continuation), so admission-time growth covers everything. `kvg_ensure` gained an
  `owner` parameter; per-slot high-water is `kvg_slot_cells[b+1]` (lazily initialized from
  `qsa_kv_elastic_cells(b+1)`). Cap = `slot_cells(b)` (--slot-context respected).
- **Shared eviction window** (#2/#3, REFINED): the loan window `[lo, top)` + `spare` list stay
  SINGLE shared state (they are cache-side, monotone, chunks fungible); only the mapped-cell count
  is per-slot. `kvg_start` prints a slot-mode line when the primary has no pools (streaming).
  Aggregate floor rule (Q4S 25%/128) applies to the shared window -> no double-give possible.
- **Trim is a follow-up**: v1 is growth-only (high-water). Slot trimming needs an idle-slot guard
  (the primary `kvg_trim` at request end is not per-slot); safe to defer — mapped RAM is never
  wrongly reclaimed, just never given back until a restart.
- **Boot line**: `strata generate: --kv-grow (--batch): N slot sessions with elastic K/V + indexer`.

**Smoke test**: pending — the 4090 is fully occupied by the running production instance (23.9/24.5
GiB); run after the planned card reboot, or with the server stopped. Compare vs today's log:
boot VRAM/slot (expect ~2.69 GiB -> ~0.3 GiB + on-demand growth), pinned RAM (5.16 GiB/slot -> 0),
`K/V grown to ... [slot]` lines under load, and token-identical greedy output vs a non-elastic run.

## Validation (2026-12-12, RTX 4090, 131072 cells, 2 slots, k8v4, greedy, thinking off)

Scripts: `smoke_elastic_kv.py` (the full smoke test), `ab_slot_elastic.py` (the pinned-cache A/B that
produced the equality result), `diag_slot_path.py` (the confounded first look, kept for the record).

**A batch slot's VRAM and RAM**: boot carves `0.20 GiB` for both slot sessions where streaming
takes `1.02 GiB` each; the per-slot pinned-RAM line is gone (mode 0), and the pools grow on demand
(`K/V grown to 32768 cells [slot] (0.53 GiB); the expert cache gave 84 slots for it, 84 hotter
experts moved to colder ones' slots (9416 of 9500 slots hold experts)`). No faults anywhere.

**Correctness**: a 27024-token conversation carried through a batch slot produces TOKEN-IDENTICAL
greedy output in elastic mode 0 and streaming mode 1, provided the expert cache holds the same
number of slots (9500 both). This is the load-bearing result: same slot, same conversation, only
the K/V + indexer live in a per-slot VMM pool instead of the arena/streamed host copy.

**The oracle caveat (important for anyone repeating this)**: token equality requires the expert
cache pinned (`--expert-cache N`) and equal in both runs. The cache's size decides which experts
are resident, and a CPU-computed expert rounds differently from a VRAM one: an unpinned A/B gave
autos of 9814 vs 10098 slots and three different texts for one prompt. A growth that evicts slots
changes residency by design, so a grown run is expected to differ in text - that is the
`--kv-grow` trade-off, not a state error. Also note the engine appends to its log file (check the
LAST matching line, not the first) and the on-disk conversation cache survives restarts.

**Still open**: slot trimming (v1 is growth-only); the `give_way` and co-read hooks ran under the
same test but without needing growth (their prompts were under the 16384-cell reserve).

## Implementation plan (single writer: parent; agents' findings feed design only)
1. Feature branch `elastic-kv-slots` off `main` (74 commits ahead of origin, clean tree).
2. Port/generalize: per-slot VmmRange KV + ix pools; growth hook; expert-cache chunk source.
3. `ninja -C build-q4lite strata`; smoke test with server stopped (ask user for timing).
4. Measure: boot VRAM/slot, decode tok/s, expert-cache coverage; compare vs today's log.