# Corrections

Corrections to published files, newest first. The original value is kept here; the git history keeps
the original file.

## 2026-12-07: KS p-value at D = 0 in `scripts/dist_compare.py`

**What was published.** `ks()` in `scripts/dist_compare.py` returned **p = 0** when the KS statistic D is 0. The
p-value is an alternating series that sums to 0 at D = 0, so two seed distributions with identical empirical
distributions got p = 0 and failed the KS criterion, the opposite of the right answer.

**Correct behaviour.** At D = 0 the tool now returns p = 1. Results with D > 0 are unchanged. This is the same fix
as in the later tool where the defect was found (`gpu-teardown-kit`, commit `041b45f`).

**What does not change.** No published number. Every KS row in `data/phase1/seed_distributions_equivalence.txt`
has D > 0 (smallest 0.042), so no p-value, failed-criterion list, calibration or verdict in this repository
changes. The data files are left as published.

**Tests.** `tests/test_dist_compare.py` (new) checks p = 1 at D = 0 (identical samples, reordered samples, and the
same distribution at another sample size), that p-values for D > 0 equal the pre-fix output exactly, and a full
run of the tool on synthetic `.dlg` files. Run with `python3 -m unittest discover -s tests`. Against the pre-fix
script the three D = 0 cases and the identical-input run fail; the rest pass.

## 2026-11-07: initcheck totals in `data/phase1/compute_sanitizer_summary.txt`

**What was published.** The three `initcheck` lines (builds `base_tensor`, `fix1_tensor`, `fix12_shfl`)
read:

```
ERROR SUMMARY: 2080 errors were not printed. Use --print-limit option to adjust the number of printed errors
```

**Why it was wrong.** That line counts the reports *not printed*, not the total. The runs used
`--print-limit 20`, and each raw log has two summary lines; the summary step kept only the last one
(`scripts/phase1.sh`, `sanitize` stage: `grep ... | tail -1`).

**Correct value.** **2100 `initcheck` errors per build**, for each of the three builds: 20 printed plus
2080 not printed. Source: the raw line `ERROR SUMMARY: 2100 errors` in each `*_initcheck.log` of the
Phase 1 sanitize stage (line 211 of each log), in the private Phase 1 results archive, whose sha256
`cb702f07ebb5266d86190f14eb89334b5b799a8de9615287646885dd915659ba` was verified before reading. The
data file now records 2100.

**What does not change.**
- The README's statement that `initcheck` gives identical reports in all three builds holds: 2100 in each.
  No other file in this repository stated 2080.
- `racecheck`: the recorded lines are correct as published. The raw line is
  `RACECHECK SUMMARY: 6 hazards displayed (1 error, 5 warnings)` for `base_tensor` and `fix1_tensor`, and
  `0 hazards displayed` for `fix12_shfl`: 6 hazards, of which 1 is an error and 5 are warnings, not 12.
- `memcheck` and `synccheck`: 0 for all three builds, unchanged.
- `scripts/phase1.sh` is left as it ran. Anyone rerunning it should read the total from the
  `ERROR SUMMARY: <n> errors` line, not from the last summary line.

**How it was found.** An audit of the same summary logic in a later tool (it kept the last line, and
summed both numbers of the racecheck line into 12), then checked here against the archived raw logs.
