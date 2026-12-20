# Lane 2: Elastic KV in the Strata core — findings

(Persisted from the code-researcher agent's report, run 4d561cba. All paths relative to
/home/ian/.local/opt/strata. Code is ground truth; anything inferred is marked "static
analysis, unconfirmed".)

## 1. `g_pools` — type, ownership, scope

- **Type/contents**: `std::vector<std::unique_ptr<ElasticPool>> g_pools` (`engine/src/core/layer.cpp:643`), inside the anonymous namespace closed at `engine/src/core/layer.cpp:721` — file-local to `layer.cpp`, one process-wide registry. Each `ElasticPool` (`engine/src/core/layer.cpp:638-642`) owns:
  - `strata::core::VmmRange range` — **one reserved VA range per QSA state**, holding virtual addresses only; physical memory is per-chunk handles (`CUmemGenericAllocationHandle`, `engine/include/strata/core/vmm.hpp:13,55-57`) mapped on demand (`VmmRange::map_range`, `vmm.hpp:58-77`). The `h_` vector is the per-chunk physical-handle table (`vmm.hpp:56`).
  - `off`, `per_slot` — each K/V array's byte offset inside the range (whole-chunk aligned) and bytes per page slot; `n_slots`, `page_size` (`layer.cpp:638-642`).
- **Creation**: in `qsa_state_init` — one pool per QSA state when `g_kv_elastic && p.mode == 0` (`layer.cpp:885`); addresses carved at chunk boundaries (`layer.cpp:894-903`), `range.reserve(at)` + initial `pool_grow(*pool, g_kv_elastic_init, …)` with a take that always returns 0 → fresh chunks (`layer.cpp:904`, `vmm.hpp:69`); the state records its index: `st.kv_elastic = (int32_t) g_pools.size(); g_pools.push_back(…)` (`layer.cpp:918-919`). Field doc: `engine/include/strata/core/layer.hpp:240-242`.
- **Scope**: **per-process, single-device.** The VMM driver API is a process singleton that captures the current device once (`cudaGetDevice(&a.dev)` at `engine/src/core/vmm.cpp:48`, `std::call_once` at `vmm.cpp:44-47`; HIP mirror `vmm.cpp:188-189`). There is no per-model or per-session key anywhere: nothing in `ElasticPool` identifies an owner, and the only back-reference is the integer index `st.kv_elastic`.
- **Can two sessions share it?** Mechanically yes — multiple states each push their own pool and their pool pointers stay valid (`layer.cpp:906-917`). But **every public operation iterates the whole registry with no pool selector**: `qsa_kv_elastic_cells` takes the **min across all pools** (`layer.cpp:728-731`), and `_need`, `_grow`, `_shrink`, `_tail`, `_mapped_bytes`, `_full_bytes` all loop `for (… : g_pools)` (`layer.cpp:733-786`). So a multi-session user gets one shared, all-or-nothing watermark, not per-session pools.

## 2. `qsa_kv_elastic_grow` / `_shrink` — signatures, call sites, take callback

Signatures (`engine/src/core/layer.cpp:745`, `:750`; declared `layer.hpp:305,307`):
```cpp
bool qsa_kv_elastic_grow(int64_t cells, const std::function<strata::core::VmmChunk()>& take);
int64_t qsa_kv_elastic_shrink(int64_t cells, const std::function<void(strata::core::VmmChunk)>& give);
```
`grow` maps every pool up to `cells` via `pool_grow` (`layer.cpp:665-720`; maps fresh chunks through `range.map_range` and zeroes them — on CUDA) then `cudaDeviceSynchronize()` (`layer.cpp:745-748`). `shrink` unmaps each pool's chunks past `cells` and hands each handle to `give` (`layer.cpp:750-762`).

**All call sites** (only `generate.cpp` calls them; no server callback, no other module):
- `qsa_kv_elastic_grow`: `generate.cpp:13050` and retry `:13054` (inside `kvg_ensure`).
- `qsa_kv_elastic_shrink`: `generate.cpp:13084` (inside `kvg_trim`).
- `qsa_kv_elastic_need`: `generate.cpp:12932`; `_cells`: `:12904, 13057, 13085`; `_tail`: `:23630, 23651, 23660, 27519`; `_mapped/_full_bytes`: logging `:12912-12913`.

**What triggers a grow**: not context growth during decode per se — it's per-request admission in the serve/generate loop, via the `kvg_ensure` lambda (`generate.cpp:12930`): before running a request whose cells exceed `kvg.cells`. Trigger sites: prompt admission (`generate.cpp:21911`), saved-conversation restore (`:21391`), parked-conversation resume (`:22702-22704`), stream restore (`:22759`), the adaptive/verify window (`:26187`), and generate-mode preflight (`:27571, 27635, 27742`). Target = `kv_grow_target(cells, step=8192, max_context)` (`generate.cpp:12931`, `engine/include/strata/core/kv_grow_rules.hpp:35-37`). Shrink trigger: `kvg_trim` at request end (`generate.cpp:13080`, called `:22916`).

**The `take` callback** (`generate.cpp:13044-13049`): pops from `kvg.spare` — physical chunks the expert cache **unmapped** out of its own VMM range (`generate.cpp:13035`, `r.unmap(c)` over chunks wholly inside the cache's `[lo, top)` slot span, `:13030-13036`). When `spare` is empty (cache at floor) it returns 0, and `VmmRange::map_range` then calls `vmm_chunk_new()` — **fresh VRAM from the driver** (`vmm.hpp:69-70`). So the funding chain is: expert-cache chunks first, new VRAM second.

**Evicted experts are neither dropped nor re-paged**: `kvg_ensure` marks them non-resident in the host residency table (`host_res[oi] = kNotResident`, `generate.cpp:13002, 13020`), optionally first swapping a hotter loan-region expert into a colder slot device-to-device (`generate.cpp:12987-13012`), then re-uploads the table (`:13038`). The expert blob itself stays in host RAM — the gate requires "every expert in RAM for the CPU to compute the ones it gives up" (`generate.cpp:8544-8545`), and the header says the CPU computes given-up experts "from RAM, like any miss" (`generate.cpp:12866-12868`). Source is `srcp` (an `ExpertSource`, `generate.cpp:9635`, set at `:9727/:9855/:10086`). Later `kvg_trim` gives chunks back and the cache refills with the profile's hottest experts (`generate.cpp:13080-13100`, `:12869-12871`).

## 3. `qsa_set_kv_elastic`

`layer.cpp:723-726`: sets the **process-global** `g_kv_elastic` (AND-ed with `vmm_available()`) and `g_kv_elastic_init`. It attaches to nothing per-layer; it is a mode switch read at session-init time. Called once from `generate.cpp:8580-8581` before `session_bytes`/`session_init` (`:8588-8592`).

What the mode changes (`engine/src/core/layer.cpp`):
- `qsa_state_bytes` excludes the K/V pool bytes when elastic (`:848-852`) — pools live outside the session arena.
- `qsa_state_init`: pool in its own VMM range instead of arena carve (`:885-919`); **only for `kv_plan` mode 0** — fully resident K/V (`:849, :885`). Streaming (mode 1) and ring (mode 2) never go elastic (`kv_plan`, `:795-815`; the `--kv-resident <= 0` gate at `generate.cpp:8552` enforces this upstream).
- No pinned host copy in elastic mode: the host K/V allocation is `if (p.mode != 0)` only (`:977`).
- `qsa_state_zero` zeroes only mapped slots via `pool_slots_mapped(*g_pools[st.kv_elastic])` (`:1049-1051`).
So yes: pool cells = KV cells of the whole context in VA, physical memory only up to what's mapped; no streaming, no host copy.

## 4. `ExpertCache::set_vmm` and the eviction path

- `set_vmm` sets a global flag: `bool g_cache_vmm = false; void ExpertCache::set_vmm(bool enabled) { g_cache_vmm = enabled; }` (`engine/src/core/expert_cache.cpp:599-603`). Called once with the same `on` as elastic (`generate.cpp:8582`).
- Effect at `open()`: when `g_cache_vmm && vmm_available()` and not segmented, the cache arena becomes a `VmmRange` with **every chunk mapped at open** (`expert_cache.cpp:650-661`), so `kvg_ensure` can later unmap individual chunks (`vmm_range()` accessor, `engine/include/strata/core/expert_cache.hpp:253,284`). Non-VMM: one `cudaMalloc` block (`expert_cache.cpp:662-667`) — nothing to give, hence `kv_grow_start`'s `cache_vmm` requirement (`kv_grow_rules.hpp:26-33`).
- **The cache itself never evicts**: "the cache does not evict" (`expert_cache.hpp:111`), "**it never evicts**, because eviction policy is a measured question" (`expert_cache.hpp:158`), `admit` refuses when full "no eviction, deliberately" (`expert_cache.cpp:801`). All K/V-driven eviction lives in `generate.cpp`'s `kvg_ensure`.
- **Granularity**: slots `[kvg.lo, kvg.top)` are given up one slot at a time (`generate.cpp:12974-12976`), but what the K/V actually takes is **whole VMM chunks wholly inside that slot span** — "a chunk a live slot shares stays" (`freeable`, `generate.cpp:12966-12972`; unmap loop `:13030-13036`).
- **Floor rule**: the give-up loop stops at `kvg.lo > kvg.floor` (`generate.cpp:12974, 12976`) — it refuses to evict everything. Under Q4S the floor is `min(top, max(128, slots/4))` — "≥ 25% of initial slots, at least 128 — so elastic KV growth never silently evicts 100% of VRAM experts" (`generate.cpp:12887-12892`); `STRATA_KV_GROW_FLOOR` overrides (`:12894-12895, 12919`). `kv_grow_start` also disables `from_cache` entirely when `top <= floor` (`kv_grow_rules.hpp:29-31`).

## 5. The exact gate at `generate.cpp:8552-8557`

Verbatim (`engine/src/program/generate.cpp:8544-8557`):
```
// the elastic K/V (--kv-grow, see kvg_ensure): one GPU, the whole K/V in VRAM (no streaming), a profiled cache
// that can give slots up, and every expert in RAM for the CPU to compute the ones it gives up
...
            const bool on = asked && !multi_gpu && o.kv_resident <= 0 &&
                            !o.expert_profile.empty() && !o.resident_cpu_experts && o.expert_cache != 0 && !remote &&
                            strata::core::vmm_available() &&
                            // the batch slots carve their own K/V and --vram-elastic's cache is not one VMM range
                            o.batch == 0 && !o.vram_elastic && o.peer_device < 0;
```
So `--kv-grow` requires, in addition to `o.batch == 0`: single GPU, `o.kv_resident <= 0` (yes — **`--kv-resident` must be 0/absent**, the whole K/V in VRAM), a non-empty expert profile, no `--resident-cpu-experts`, an expert cache enabled, no remote expert cache, VMM available, no `--vram-elastic` (that cache uses segmented VMM, not one range — `expert_cache.cpp:644-649`), no `--peer-device`. Refusal message at `:8558-8560`. The sibling gate `g_kv_lend` (STRATA_PREFILL_KV_LEND) repeats `o.batch == 0 && !o.vram_elastic && o.peer_device < 0` plus `o.kv_resident <= 0` and serve conditions (`:8573-8575`), and the serve read path re-checks `o.batch <= 0` (`:23431-23432`).

Why batch is excluded: batch slots are carved as **whole separate `SessionState`s** ("`--batch`: every stage carves o.batch more sessions like its own", `generate.cpp:8641-8642`), each `cudaMalloc`'d via `session_bytes`/`session_init` at `:9032-9038` — with elastic off, `qsa_state_bytes` includes the full pool (`layer.cpp:849`) and `qsa_state_init` carves pools from the arena (`layer.cpp:921-940`), i.e. fully resident K/V per slot. That is what "the batch slots carve their own K/V" means.

## 6. Per-session vs global state; what breaks with 3 interleaved slots

**Per-session state that exists**: only `QsaState::kv_elastic` (an int32 index into `g_pools`, `layer.hpp:240-242`) and the state's pool pointers (`st.k_q` etc. into `range.base()`, `layer.cpp:906-917`, fixed addresses so graphs stay valid — `layer.hpp:294-296`). `qsa_state_zero` correctly uses the per-state index (`layer.cpp:1051`).

**Everything else is global**: `g_kv_elastic`, `g_kv_elastic_init` (`layer.cpp:636-637`); the whole `g_pools` registry; the single-device VMM API (`vmm.cpp:42-48`); and in `generate.cpp` the entire grow state — one `KvGrow kvg` struct with one `cells` watermark, one `[lo, top)` loan window, one `floor`, one `spare` chunk list (`generate.cpp:12872-12880`).

**What breaks if three batch slots each call `qsa_kv_elastic_grow` interleaved** (static analysis, unconfirmed by test):
1. **Cross-pool over-mapping**: `qsa_kv_elastic_grow` grows *every* pool (`layer.cpp:745-747`), so slot A's grow maps and zeroes physical chunks in slots B's and C's pools — correct data-wise (fresh chunks are zeroed, `layer.cpp:706-712`) but wrong accounting: memory is committed for contexts nobody asked for.
2. **Shrink corrupts other slots**: `qsa_kv_elastic_shrink` unmaps past-target chunks in *every* pool (`layer.cpp:750-762`) — a trim for a short request on slot A would unmap live K/V cells of slots B/C mid-decode → illegal memory access. This is the hard break.
3. **Shared watermark**: `qsa_kv_elastic_cells()` returns the min across pools (`layer.cpp:728-731`), so per-slot "how much room do I have" is meaningless.
4. **Shared cache loan**: the single `kvg.lo/top/floor/spare` would double-give the same cache chunks to two slots (the `freeable` scan is over the whole cache range, `generate.cpp:12966-12972`), and the floor is global, so total evictions across slots are unbounded by the per-slot rule.
5. **Quiesce contention**: grow/shrink require "nothing running on the device" (`layer.hpp:303-304`; `cudaDeviceSynchronize` at `layer.cpp:747`, D2D sync at `generate.cpp:13017-13021`) — with three concurrent decoding slots, every grow must stall all of them; the existing `quiesce` callbacks (`adapt_quiesce`/`kv_quiesce`, `generate.cpp:21907`) are single-request, not multi-slot.
6. Note also: if elastic were merely *enabled* with batch slots present, each slot's `session_init` would push its own pools into `g_pools` (`layer.cpp:918-919`) — the registry would silently contain slot pools, which is exactly why the `o.batch == 0` gate exists rather than a runtime check.

## Minimal change list to extend the core elastic path to slots

1. **Add a pool-group selector to the core API**: e.g. `qsa_kv_elastic_grow(group, cells, take)` where a group is a set of pool indices; keep the all-pools versions as group = everything. (`layer.cpp:728-786` all need the loop bounded.)
2. **Give `ElasticPool` an owner tag** (session/slot id) set at `layer.cpp:918-919`, so groups can be formed without global indices going stale, and `qsa_state_zero`'s registry lookup stays safe (`layer.cpp:1051`).
3. **Per-slot `KvGrow` state in `generate.cpp`**: move `kvg.cells/lo/top/floor/spare` (`:12872-12880`) into a per-slot struct; `kvg_ensure`/`kvg_trim` (`:12930, :13080`) take the slot.
4. **Partition the cache loan window per slot**: `[lo, top)` slices must not overlap across slots (`:12966-12976`), and the floor must be split (e.g. `floor * slots` budget) so the aggregate never evicts below the Q4S 25%/128 rule (`:12892`).
5. **Quiesce across all active slots** before any grow/shrink (`:12930` `quiesce` contract, `layer.hpp:303-304`) — the serve loop must pause all batch windows, since `pool_grow`'s memset and the cache's D2D swaps (`:13017-13021`) cannot run under concurrent decode.
6. Relax the `o.batch == 0` gates (`generate.cpp:8556, 8574, 23431`) only after 1-5 land; the `!o.vram_elastic` and `o.kv_resident <= 0` requirements can stay.

## Summary

**(a) Can `g_pools` serve multiple slots as-is? No.** It is a process-global, single-device registry (`engine/src/core/layer.cpp:643`, anonymous namespace to `:721`; VMM device captured once at `engine/src/core/vmm.cpp:42-48`). Multiple sessions *can* coexist in it — each `QsaState` pushes its own pool and stores only an index (`layer.cpp:918-919`, `layer.hpp:240-242`) — but every operation (`_cells/_need/_grow/_shrink/_tail`, `layer.cpp:728-786`) iterates **all** pools with no selector, and `_cells` is the min across pools. Grow over-maps every slot's pools; shrink **unmaps live K/V of other slots** — the hard corruption.

**(b) Grow callback chain, end to end:** serve request admission (`generate.cpp:21911` etc.) → `kvg_ensure` (`:12930`) → `kv_grow_target` (`kv_grow_rules.hpp:35`) → `qsa_kv_elastic_need` (`layer.cpp:733`) → evict expert-cache slots down to `kvg.floor` (Q4S floor = max(128, slots/4), `:12892`; loop stops at `kvg.lo > kvg.floor`, `:12974-12976`), marking experts `kNotResident` (`:13020`) — blobs stay in host RAM, CPU computes them like a miss (`:8544-8545, 12866-12868`) — and unmapping their whole chunks into `kvg.spare` (`:13035`) → `qsa_kv_elastic_grow(target, grow_take)` (`:13050`, `layer.cpp:745`), where `grow_take` (`:13044-13049`) supplies cache chunks or 0 → fresh `vmm_chunk_new()` (`vmm.hpp:69`).

**(c) Minimal change list:** (1) group/pool-selector parameter on the core elastic APIs; (2) owner tag on `ElasticPool`; (3) per-slot `KvGrow` watermark/loan/spare state; (4) disjoint per-slot `[lo,top)` cache windows with a split floor; (5) quiesce all active batch slots before grow/shrink; (6) only then relax `o.batch == 0` at `generate.cpp:8556/8574/23431`.