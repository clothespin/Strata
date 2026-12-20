# Parallel elastic K/V for batch slots

Design notes for the batch slots' elastic K/V and indexer (`--batch` + `--kv-grow`), the work that made
each slot's pools a per-slot VMM range mapped only as far as its conversation grows.

| File | What |
| --- | --- |
| [design.md](design.md) | The design, the verified facts, the decisions, and the implementation status with the measured results |
| [lane1-slot-side.md](lane1-slot-side.md) | Survey: where a slot's K/V and indexer are carved, what is linear in cells |
| [lane2-elastic-side.md](lane2-elastic-side.md) | Survey: the primary session's elastic pools, the operations that must become per-owner |

## Tests

The end-to-end tests live in `tools/bench/` because they drive a real engine through the Terminal server
(they need a free GPU, a 35B pack and about a minute per run):

| Script | What it checks |
| --- | --- |
| `trim_slot_test.py` | A growth reclaims an idle slot's cells: the slots grow to 32768, 32768 and 98304 cells, the 80K prompt then trims both idle ones to the reserve (70 chunks each), no fault, and a follow-up on a trimmed conversation answers |
| `ab_slot_elastic.py` | Token parity: the same conversation through a slot gives identical greedy output with elastic pools (mode 0) and streaming ones (mode 1) |
| `smoke_elastic_kv.py` | The whole flight: a concurrent burst through batch slots, plus a park/restore of the conversation |
| `diag_slot_path.py` | The first look (kept for the record): it compares solo, streaming-slot and elastic-slot runs - see the caveat below |

Every script takes `STRATA_ROOT` (a source checkout, default `/home/ian/.local/opt/strata`) and
`STRATA_SERVER_CONFIG` (a server JSON, default the RadixArk-NVFP4 triplet preset), and only the scripts can
run one at a time: each owns the card while it runs. Stop a running server first.

## The oracle caveat (cost a day to learn)

**Token equality requires the expert cache pinned and equal** (`--expert-cache N` in every variant). The
cache's size decides which experts are resident, and a CPU-computed expert rounds differently from a
VRAM-computed one: an unpinned A/B gave autos of 9814 vs 10098 slots and three different texts for one
prompt, which looks exactly like a state bug and is not one. A growth that evicts cache slots changes
residency by design, so a *grown* run is legitimately allowed to differ in text - that is `--kv-grow`'s
trade-off, not an error.

Two smaller traps: the engine appends to its log file (read the LAST matching line, not the first), and the
on-disk conversation cache survives restarts (a later run may reuse an earlier run's parked conversation).
