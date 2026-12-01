# dictstore — dictionary-compressed local table store with incremental updates

A small columnar store that keeps a **group-shared dictionary** for each row
group, accepts **point updates** without rewriting the group every time, and
lets a reader keep a **consistent snapshot while a rewrite happens underneath
it**.

No third-party dependencies; Python 3.10+.

```
python3 -m unittest discover -s tests -v     # 42 tests
python3 bench/benchmark.py                   # amortisation comparison
```

## Layout

```
dictstore/
  codec.py     plain / dictionary bodies, bit-packed codes, slot & range decode
  values.py    value normalisation, type-tagged identity, size heuristics
  persist.py   WAL (CRC'd JSON lines), segment files, snapshots
  store.py     row groups, version chains, deltas, policies, MVCC, recovery
  errors.py    exception hierarchy
tests/         encoding, admission, update batching, budget, snapshots,
               recovery, compressed-vs-plain reference, concurrency
bench/         immediate vs accumulated vs plain comparison
```

### Row groups and encoding

A column is split into immutable base row groups of `group_size` rows.  A base
body is either:

* **plain** — every value stored verbatim;
* **dict** — `dictionary` (first-occurrence order) + `bit_width` +
  `codes`, a little-endian bit-packed stream at `max(1, ceil(log2(k)))` bits
  per position.  The dictionary is shared by the whole group, so a group of
  1024 rows drawn from 40 keys stores 40 strings, not 1024.

A point read unpacks exactly one code (`codec.decode_slot`); a range read
unpacks exactly its width (`codec.decode_range`).  Dictionary values keep their
type identity: `True`, `1`, `1.0` are distinct dictionary entries, as are
`0.0` and `-0.0`, and `NaN` is self-identical for membership.

### Deltas: admit or park

Point updates never rewrite the base group.  Each update commit appends one or
more **delta entries** holding only the updated slots:

| delta kind | holds | when |
|---|---|---|
| `shared` | packed codes only | the value is already in the base dictionary |
| `extend` | codes over `base dictionary ++ extras` | a new value that repeats, or the dictionary still has room (`entries + 1 <= n/4`) |
| `parked` | plain values | a one-off new value in a mature dictionary |

Values repeated *within one batch* are admitted once, so N updates of the same
new value cost one dictionary entry and one code per slot.  One-off values are
parked independently instead of silently bloating the shared dictionary.

`Store.update_many(table, column, [(row, value), ...])` is one atomic commit:
duplicate rows are folded last-write-wins into **one** delta entry, and updates
that touch several groups still produce a single WAL record.  So a burst of
updates to one row does not produce a burst of delta generations or rewrites.

### Write policies

| policy | behaviour | amplifies |
|---|---|---|
| `IMMEDIATE` | every update rewrites the group | writes |
| `ACCUMULATE` | every update appends a delta; unbounded delta space | reads, space |
| `AUTO` (default) | append deltas, but if `delta_size + incoming > delta_budget_chars`, fold **in the same commit** | — |

`AUTO` proves the "no silent over-limit merge" rule after every commit:
`Store._assert_budget` raises if any group's delta bytes exceed the budget.
Pruning likewise drops superseded base bodies from the in-memory cache as soon
as no live snapshot needs them (their files stay until a checkpoint, because
un-checkpointed WAL records may still reference them).

### Snapshots and rewrites

`store.begin()` pins a commit sequence.  A group is a **version chain**; a read
at sequence `s` picks the newest version with `seq <= s` and replays only the
deltas with `seq <= s`.  A rewrite by a newer commit appends a new version and
does not disturb an older reader: the old base body and the deltas that
reference its dictionary remain reachable.  Reads of rows inserted after the
snapshot raise `NotFoundError`.

A delta's codes reference the dictionary of the base version named by
`base_seg` / `base_len`.  Because a rewrite renumbers the dictionary, this
pairing is part of the stored record, not an assumption.

### Recovery

Every commit is one CRC-checked WAL line `{"seq": n, "ops": [...]}`.  Segment
files are fsynced before the WAL line that references them.  Recovery:

1. loads `snapshot.bin` (inline base bodies + latest deltas), if present;
2. replays WAL commits with `seq` greater than the snapshot's — so a crash
   between snapshot write and WAL truncation is harmless;
3. discards a torn trailing WAL line and rewrites the prefix cleanly;
4. **validates every delta encoding** against its recovered base body: code
   width must be able to hold codes for `base_len + extras`, every code must
   land inside that range, and a delta may not reference a plain base.

Step 4 is what "check the encoding references after recovery" means in
practice.  A snapshot with a truncated code stream or an impossible code is
rejected with `RecoveryError` rather than silently decoding the wrong value.

`close()` checkpoints (snapshot + WAL truncate + segment cleanup).  Dropping a
store without `close()` is treated as a crash: `__del__` only closes the WAL,
never checkpoints, so a surviving transaction is not moved underneath.

## Benchmark

Workload: 8192 rows, 8 groups of 1024, `delta_budget_chars=512`; update batches
of up to 10 rows.  `sparse` = 240 updates total, `dense` = 1600 updates with
45% novel values.  `readCodes` counts dictionary codes decoded while point-
reading every row and scanning every row in 64-row windows.

```
regime   enc    policy        rewr resident of-which   deltaB  segWrite      wal  deltaN readCodes recovered
                                      bytes    dictB    bytes     bytes    bytes            codes
sparse   dict   immediate      140     9.1K     1.1K        0    309.7K    19.2K       0    16384 yes
sparse   dict   auto             0     9.3K      880      598     16.6K    29.2K     140    16384 yes
sparse   dict   accumulate       0     9.3K      880      598     16.6K    29.2K     140    16384 yes
sparse   plain  immediate      140    63.7K        0        0     1.79M    19.2K       0        0 yes
sparse   plain  auto             0    65.5K        0     2.0K     96.5K    31.0K     140        0 yes
sparse   plain  accumulate       0    65.5K        0     2.0K     96.5K    31.0K     140        0 yes
dense    dict   immediate      935    21.6K     9.0K        0     2.94M   123.5K       0    16384 yes
dense    dict   auto            23    21.7K     8.0K     1.9K     94.9K   200.9K     101    16384 yes
dense    dict   accumulate       0    22.8K      880    14.1K     16.6K   203.5K     935    16384 yes
dense    plain  immediate      935    69.8K        0        0    11.72M   123.5K       0        0 yes
dense    plain  auto            32    71.3K        0     2.3K    496.2K   204.8K     103        0 yes
dense    plain  accumulate       0    82.7K        0    19.2K     96.5K   208.6K     935        0 yes
```

What the numbers say:

* **Dictionary compression** cuts resident space ~7× (`9–22K` vs `64–83K`) and
  segment writes ~4–40×: plain IMMEDIATE rewrites 11.7 MB in the dense regime,
  dict AUTO writes 95 KB.  Partially-filled dictionaries are still shared by
  the whole group — the dense AUTO row's 8.0 KB dictionary is reused across
  all 8 groups' codes.
* **Write amplification**: IMMEDIATE rewrites 935 groups in dense (every
  update); AUTO rewrites 23; ACCUMULATE rewrites none.  Immediate's segment
  write volume is 30× AUTO's.
* **Read amplification**: dict point/range reads decode one code per slot
  (16384 codes for the 2× sweep) regardless of policy.  Accumulating deltas
  makes each read consult the delta chain first — visible as more code decodes
  in dictionary `accumulate` — while AUTO folds often enough to keep the chain
  short (101 vs 935 delta entries).
* **Space**: ACCUMULATE's delta space grows without bound (14.1 KB dense);
  AUTO keeps it under the 512-char budget per group by folding in-commit.
* **Correctness**: every run is reopened and the whole column compared with
  the expected logical values; all twelve report `yes`, and a randomized
  model test (30 trials across policies, group sizes, budgets, compressions)
  checks read results before close, after checkpoint, and after recovery.

## Known limitations

* Single-process, in-process locking only; a WAL is owned by one `Store`.
* Only appending inserts are supported; there is no delete.
* A snapshot pins versions in memory; long-lived snapshots keep old base bodies
  cached.  Deleting a segment file still waits for a checkpoint because the
  WAL may reference it.
* `dictionary_bytes` counts raw value bytes, not Python object overhead.
