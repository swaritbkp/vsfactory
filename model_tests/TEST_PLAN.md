# Knotwork Enhance: test plan (written before any test was run)

Branch `Enhance`. This plan was fixed before the runs it describes. Anything decided after
seeing results is marked as a deviation in the report.

## Questions

1. Does the repository still pass its own quality bar after the Enhance changes?
   (format, lint, types, import contracts, full pytest, golden self-test)
2. Does the trusted kernel catch every injected render fault on new, fresh seeds,
   including the two new meter-board faults? And how often does it wrongly quarantine a clean scene?
3. How often does each plugin produce a certified item? This covers the old ones (tangle, gauge,
   panel, rack_patch) and the new ones (meterboard, pcb).
4. How well do current Claude models answer certified items from each puzzle type and family,
   compared with guessing?

## Fixed choices

- **Seeds.** Fresh root seeds, never used for any committed artifact: 20261130, 20261131, 20261132
  and 20261133 for fault and certification runs; 20261201 for the model test pool.
  The published pool used `--seed 101`, so there is no overlap.
- **Fault matrix.** `knot mutate`, every fault M1 to M16 on 4 seeds, plus the clean controls that
  mutate runs. A fault counts as caught only when the certificate carries that fault's expected
  error code.
- **Certification rates.** `knot generate` per plugin on the 4 seeds. Rate = certified items over
  attempted candidates, from `stats.json`.
- **Model pool.** Certified items only, sampled per family with the run-seeded balance. Each model
  sees the 768-px image and the question text, nothing else: no manifest, claims, masks or answers
  in the pack folder. Answers are scored with the repository's own `grade()`.
- **Models.** Claude Opus 5.5, Sonnet 5.5 and Haiku 5.5, run as sub-agents of this session, so
  there is no API cost. Each is told to answer by looking only, without running code on the image.
- **Repeats.** Every item is asked twice per model, in separate runs with shuffled order, to measure
  self-agreement. Accuracy uses the first try. Agreement is reported separately.
- **Statistics.** Accuracy with Wilson 95% intervals. Baselines on the same items:
  - uniform guess over the options (chance)
  - always-majority answer
  - for number answers, the scale midpoint graded with the same tolerance

  Model differences are called real only when the Wilson intervals do not overlap. Otherwise they
  are reported as ties.
- **Breakdowns.** By puzzle type, by family, and by difficulty (cable count, meter count, number of
  digital meters).
- **Error analysis.** Every wrong answer is classified by hand from the image as one of: trace
  error, crossing miscount, layer error, dial misread, LCD misread, bar miscount, unit mistake,
  format failure, or other. Up to 6 example images go in the report.

## Known limits, stated up front

- Sub-agents have tools. They are told not to run code, but this cannot be enforced.
- The sample sizes give wide intervals per family (about plus or minus 15 to 20 points at
  n = 20 to 30). The report says so wherever it compares families.
- One prompt wording per family, with no prompt search.
- Model outputs are not deterministic, so the repeat run is the only check on that.
