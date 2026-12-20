# Lane 1 — Slot-side session memory map (READ-ONLY investigation)

(Persisted from the code-researcher agent's report, run 5c8c4dc8. Repo:
/home/ian/.local/opt/strata, branch main. Geometry analyzed: `q4_lite`
(build-q4lite/CMakeCache.txt:594 → engine/include/strata/core/geometries/q4_lite.hpp):
n_embd 2048, 40 layers, qsa_interval 4 → **10 QSA layers** (l%4==3) + 30 GDN,
n_head_kv 2, head_dim 256, idx_key_dim 128, idx_block 4, page_size 4
(engine/include/strata/kernels/qsa.hpp:119), ssm_state 128×32 heads, conv_channels 8192,
value_dim 4096. Default KV format is **fp16** (engine/src/program/generate.cpp:877).
Slot context M = 262144 cells. All sizes below are **static arithmetic from the size
formulas**, not measurements.)

## ⚠ Discrepancy with the inherited "verified facts"

The fact "~5.09 GiB of the ~5.50 GiB per slot is QSA indexer (ix) pools; KV proper is small" is
**contradicted by static analysis**:

- ix (`idx_pooled`) = `(M/idx_block + 2) × idx_dim × 4` = `(65536+2) × 128 × 4` = **32.0 MiB per
  QSA layer** (engine/src/core/layer.cpp:799, layer.cpp:955) → **10 × 32 MiB ≈ 0.31 GiB total**.
- KV pools (fp16 default) = `pages × page_size × n_head_kv × head_dim × 2 × 2` =
  `65536 × 4 × 2 × 256 × 2 × 2` = **512.0 MiB per QSA layer** (layer.cpp:822) →
  **10 × 512 MiB = 5.00 GiB total**.
- Plus RoPE cos/sin 64 MiB (first state only, layer.cpp:858), GDN state ~63 MiB → total ≈
  5.4–5.5 GiB, matching the boot figure.

So under default `--kv fp16`, **KV pools are the ~5 GiB, ix is ~0.3 GiB**. The elastic design must
target the KV pools first; ix elastic-ization is secondary. (If the cited boot run used
`--kv q4_0`/`int8`, KV halves/quarters and the attribution changes — unconfirmed; re-check the
boot log or the run's argv.)

## Q1 — SessionState buffer table

`SessionState` (declared engine/include/strata/core/session.hpp:32-97) is carved from **one
contiguous `cudaMalloc` arena**; `session_bytes` prices it (engine/src/core/session.cpp:55-81),
`session_init` carves with an aligning `take()` cursor (session.cpp:83-165, 256-byte alignment,
session.cpp:35).

| # | Buffer | Carve site | Size formula | Scales with cells? | Size @ M=262144 (q4_lite, fp16) | VMM candidate |
|---|--------|-----------|--------------|--------------------|----------------------------------|---------------|
| 1 | `gdn` scratch (`gdn_buffers_bytes`) | session.cpp:118; formula engine/src/core/layer.cpp:213-... | q8k/n_embd + conv/ssm scratch, one layer's worth | no | ~0.1–0.2 MiB | no (tiny) |
| 2 | `gdn_state` | session.cpp:119; floats session.cpp:44-47 | `gdn_alloc × (128·32·128 + 8192·3) × 4 B` = 2.09 MiB/GDN layer | no (layers) | 30 × 2.09 MiB ≈ **62.8 MiB** | no |
| 3a | QSA **KV pools** (k/v per layer) | inside `qsa_state_arena` via `qsa_state_init` cursor, layer.cpp:921-939 | `kv_pool_bytes` layer.cpp:815-822: fp16 `pages·page·n_head_kv·head_dim·2·2` | **yes, linear** | 512 MiB × 10 = **5.00 GiB** | **yes — primary target** (already chunk-aligned in elastic mode, layer.cpp:891-903) |
| 3b | QSA **idx_pooled** (ix) | layer.cpp:955 | `(M/idx_block + 2) × idx_dim × 4` (layer.cpp:799) | **yes, linear** | 32 MiB × 10 = **0.31 GiB** | **yes** (contiguous run; one VmmRange per state or per slot) |
| 3c | QSA page_table / idx_tail / idx_dead / step / pos | layer.cpp:940-963 | `pages×4` + tiny | weakly (pages) | ~0.26 MiB/layer | no |
| 3d | QSA **RoPE cos/sin** (first state only) | layer.cpp:959-963; counted at session.cpp:75 | `M × (n_rot/2) × 4 × 2` | **yes, linear** | 64 MiB (once per session) | optional |
| 4 | `qsa_buf_arena` (`qsa_bufs`) | session.cpp:134; formula layer.cpp:1095-1107 | one per session (shared by the 10 QSA layers); `cell_scores` = `M×4`; rest fixed at selection cap `min(32768, 2048+3)=2051` | ~1 MiB of it | ~20–30 MiB | no |
| 5 | `moe_arena` | session.cpp:145; formula layer.cpp:386-... | n_embd/n_expert/k scratch | no | small fixed | no |
| 6 | `block_arena` (incl. `R`) | session.cpp:147; formula layer.cpp:1496-1507 | `hc×n_embd×4` + scratch | no | small fixed | no |
| 7 | `ple_hist` | session.cpp:151; session.cpp:50-52 | `NG_HIST × NG_HC_DIM × 4` | no | small fixed | no |
| — | `+4096` slack, 256-align | session.cpp:80 | | | | |

Everything is one contiguous device allocation per slot (`cudaMalloc(&buf, session_bytes(...))`,
generate.cpp:9038), so a per-slot VMM design can map KV+ix as one or two reserved virtual ranges per
state without touching the other buffers. The elastic branch already demonstrates the pattern:
per-array offsets rounded to the 2 MiB VMM granularity inside one `VmmRange` (layer.cpp:891-903).

## Q2 — Where the ix pools live

- **Inside `SessionState`**, not separate allocations: `QsaState::idx_pooled` is carved from the
  session's `qsa_state_arena` by `session_init` (engine/src/core/session.cpp:127, layer.cpp:955;
  `idx_tail`/`idx_dead` adjacent at layer.cpp:951-952). Zeroed by `session_zero` at layer.cpp:1075.
- Sizing: `pooled_rows = max_cells / idx_block + 2` (layer.cpp:799), i.e. **linear in
  `--slot-context`**, 512 B per row (128 floats). See discrepancy note above for totals.
- The **q4lite stack** has a separate, already-elastic ix mechanism (`AttnState::ix_elastic`,
  `ix_pooled` in a KvElastic VMM pool: engine/src/q4lite/q4_attn.hpp:48-52, 210;
  engine/src/q4lite/q4_attn.cu:482-541, q4_mixers_fn.cu:167) — but that is the q4lite attention
  path, **not** the core `SessionState` path the batch slots use. Useful as a design precedent, not
  as the change site.
- The core elastic KV (`g_kv_elastic`) covers **only the KV pools**; when it is on,
  `qsa_state_bytes` skips the KV bytes (layer.cpp:849-851) but ix stays in the arena.

## Q3 — `slot_cells(b)` and the lo/hi layer partition

- `slot_cells(b)` = `o.slot_context[b]` if `--slot-context` given and in range, else
  `o.max_context` (generate.cpp:8863-8866). Entries are validated: clamped to `≤ max_context`,
  floored at 8192 (generate.cpp:8929-8946).
- Slot carve loop (generate.cpp:9028-9050): for stage `k` (0 = CUDA0, else GPU stage `k-1`),
  `lo = 0` and `hi = multi_gpu ? split_at[0] : -1` for k=0, `lo/hi = stages[k-1]->lb / ->le` for
  k>0 (generate.cpp:9030-9032). Each slot is
  `cudaMalloc(session_bytes(g, slot_cells(b), K, lo, hi))` + `session_init` (generate.cpp:9033-9038).
- `split_at` comes from the layer-split search (generate.cpp:8340, validity checks
  generate.cpp:5329-5330). **Layers** partition across GPUs; **cells do not** — every stage carves
  the full `max_cells`/`slot_cells` worth of KV+ix for the layers it owns (`q_n`/`gdn_n` derived
  from `[layer_lo, layer_hi)` at session.cpp:62-69). A RAM guard also scales pinned-KV cost per
  slot cells (generate.cpp:8990-8998).

## Q4 — Primary session vs slots; the elastic gate

- The primary (non-batch) session uses the **same** `cudaMalloc` + `session_bytes`/`session_init`
  path: generate.cpp:8584-8588 (`hi0 = multi_gpu ? split_at[0] : -1`), same for layer-split stage
  sessions (generate.cpp:8620-8621).
- Difference: just before it, generate.cpp:8545-8583 decides `--kv-grow` / `STRATA_KV_GROW` and
  calls `qsa_set_kv_elastic(on, init_cells)` (generate.cpp:8583; engine/src/core/layer.cpp:723-727).
  The gate requires `!multi_gpu && kv_resident<=0 && expert profile && o.batch == 0 &&
  !vram_elastic && !peer_device` (generate.cpp:8553-8558, the `o.batch == 0` clause with comment
  "the batch slots carve their own K/V"). `STRATA_PREFILL_KV_LEND` on sm_86 forces elastic with
  **all** cells mapped (generate.cpp:8582).
- When elastic is on: each `QsaState` creates its own `ElasticPool` pushed into the
  **process-global** `g_pools` (layer.cpp:638-643), reserving a VMM range sized for all pages and
  mapping only `g_kv_elastic_init` cells (layer.cpp:885-921); `session_bytes` omits the KV bytes
  (layer.cpp:849). Runtime growth is `kvg_ensure` (generate.cpp:12929-13054) calling
  `qsa_kv_elastic_grow/shrink/tail` (layer.cpp:748-775), which iterate `g_pools` — a global,
  slot-unaware design.

## Q5 — Slot lifecycle today

- Slots are carved once at boot (generate.cpp:9028-9077) and **never freed or evicted at runtime**.
  `cudaFree` appears only on the carve-failure path (generate.cpp:9040). `bslot_ss`
  (generate.cpp:8860) holds `unique_ptr<SessionState>`; even `resize`/`clear` (generate.cpp:9064-9068)
  cannot free the device arena because `SessionState` never stores the top-level `cudaMalloc` base
  (only the sub-arena pointers `qsa_state_arena`/`moe_arena`/`block_arena`, session.hpp:55-61;
  `session_release` at session.cpp:228-241 only unregisters the RoPE table).
- Slot context is **fixed at boot**. A slot that exhausts its cells reports end-of-generation with
  reason "grow" (`slot_end`, generate.cpp:8875, used at generate.cpp:19761, 20436, 20454, 20614);
  the server then carries the conversation on in a larger slot or on the solo path from the cached
  conversation (generate.cpp:8866-8868 comment), optionally parking it (`ParkSource` from the slot
  session, generate.cpp:19281-19288). No runtime reallocation of a slot exists.

## Q6 — VMM helpers in core

Yes, VMM is **not** q4lite-only:

- engine/include/strata/core/vmm.hpp:24 — `VmmRange` with `reserve`, `map_range` (chunk reuse via a
  `take()` callback), `unmap`, `handle`, granularity helpers (vmm.hpp:31-52).
- engine/src/core/vmm.cpp — resolves `cuMemAddressReserve/Create/Map/Unmap/SetAccess/Release/GetAllocationGranularity`
  via dlopen (vmm.cpp:16-51); 2 MiB chunks.
- Core consumers: elastic KV (layer.cpp:638-775), expert cache (engine/src/core/expert_cache.cpp:359+),
  split store (engine/src/split/src/store.cpp).
- q4lite consumers: engine/src/q4lite/q4_elastic.cu:7,85,273 (elastic experts + KvElastic, including
  the elastic-ix precedent q4_attn.cu:482-541).

## Change sites for elastic (VMM-backed) slots

1. **`engine/src/program/generate.cpp:9033-9038`** — the per-slot `cudaMalloc` + `session_init`
   loop (and `session_bytes` pricing at 9033). Replace with reserve-virtual + commit-initial; the
   arena's non-KV part can stay a plain `cudaMalloc` or fold into the reserved range.
2. **`engine/src/core/session.cpp:55-81` (`session_bytes`)** — must omit VMM-backed KV (+ix) bytes
   when slot elasticity is enabled, mirroring the existing exclusion at layer.cpp:849-851, and
   expose a "committed now" vs "reserved" figure for the boot log / expert-cache sizing
   (generate.cpp:9085).
3. **`engine/src/core/layer.cpp:845-958` (`qsa_state_bytes`/`qsa_state_init`)** — extend the
   elastic branch (layer.cpp:885-921) to (a) also cover `idx_pooled` (layer.cpp:955) and (b) support
   per-slot pools instead of only the global `g_pools` (layer.cpp:643, indexed via `st.kv_elastic`,
   layer.cpp:920), so grow/shrink can target one slot.
4. **`engine/src/program/generate.cpp:8553-8583` (elastic gate) + 12929-13084 (`kvg_ensure`/shrink)**
   — drop/relax the `o.batch == 0` gate and add a per-slot grow/evict path in the serve loop (the
   single-session grower operates on global `g_pools` via `qsa_kv_elastic_grow/shrink`,
   layer.cpp:748-775).
5. **Slot lifecycle, generate.cpp:8860, 9064-9068, 8875** — store the arena base (or VmmRange) in
   `SessionState` so slots can be freed/partially unmapped; the "grow" verdict could then grow a
   slot in place instead of handing the conversation to a larger slot.