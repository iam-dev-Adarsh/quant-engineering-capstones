# Engineering notes

Every problem met while building this, how it was detected, and what it cost.
The failures are kept because the fix is only credible alongside the evidence
that the failure was real.

## 1. Factors are in percent, stock returns are in decimal

**Symptom.** Plausible-looking output with every beta inflated a hundredfold.

**Cause.** The French files quote monthly returns in percent: a market return
of 2.89 means 2.89%. Price-derived returns are decimal floats. Nothing in the
arithmetic complains, because a slope rescales with its regressor.

**Fix.** `parse_french_factors` divides the whole frame by 100 at the point of
parsing, so no downstream code ever sees percent.

**Guard.** A test asserts the largest absolute market factor is below 0.5. A
monthly market move above 50% is a scaling bug, never a market event.

## 2. The factor file contains annual tables after the monthly block

**Symptom.** `read_csv` either raised on ragged rows or, with different
arguments, produced rows whose first column held a four-digit year.

**Cause.** One file holds a monthly block, a blank line, then annual and
multi-year tables sharing the same columns.

**Fix.** The monthly block is located structurally: a row counts only if its
first field is a six-digit year-month. The block ends at the first row that is
neither monthly nor a four-digit year label. Annual data is discarded rather
than guessed at.

**Guard.** Row widths must all equal five, so a truncated line fails loudly
instead of shifting columns.

## 3. The factor file is not UTF-8

**Symptom.** `UnicodeDecodeError` on the first header line.

**Cause.** The header uses dashes and accented characters in latin-1.

**Fix.** Decode as latin-1, which maps every byte and cannot fail.

## 4. Percent-scaled betas would still have passed a sloppy test

**Symptom.** None; this is a test-design problem.

**Cause.** A test that only checks `beta == statsmodels_beta` would have been
satisfied by both implementations sharing the same wrong input.

**Fix.** Add a test asserting that feeding percent-scaled factors produces
exactly `beta / 100`. The bug has to be loud wherever it appears.

## 5. Yahoo repeats the final month

**Symptom.** More price rows than months, and one duplicate month-end.

**Cause.** The chart API emits an extra row for the boundary timestamp.

**Fix.** Resample to month-end keeping the last observation, then drop duplicate
label index entries. The set of affected tickers is returned in
`PricePanel.duplicates_removed` and is printed by the report.

**Guard.** The missing-month check raises if any month is absent inside a
ticker's own history, so a silently dropped row cannot survive.

## 6. Alignment was off by one month

**Symptom.** The first complete run raised `ValueError: a slope has zero
standard error`. That message was correct but pointed at the wrong suspect.

**Cause.** `Dataset` originally exposed prices, and the analysis re-differenced
them. Differencing an already-trimmed frame drops another month, leaving 248
returns against 249 factors. NumPy aligned nothing and broadcast a 248-length
response against a 249-length design.

**Fix.** `Dataset` now carries returns, not prices, and exposes
`excess_returns`. The alignment is done once, on returns, inside `load_dataset`.

**Lesson.** A value object that stores an intermediate invites its consumer to
redo the transformation. Store the frame the consumers actually need.

## 7. `adjclose` against `close`

**Cause.** Raw `close` is not adjusted for splits or dividends. Using it on a
twenty-year window across dividend payers understates total return and warps
every beta.

**Fix.** Only `adjclose` is read. The raw close is ignored entirely rather than
kept around as a temptation.

## 8. A bootstrap sign convention bug

**Symptom.** Caught before running; the weight vector was written as `[-1, 1]`
in a context that suggested correctness but read backwards.

**Fix.** Rademacher weights `{-1, +1}` with equal probability, drawn per
observation per replication. The pair is symmetric, so the estimate is unbiased
either way, but the intent is stated in a comment so a reader can check it.

## 9. A test that could not fail

**Symptom.** `assert abs(shifted.alpha - base.alpha - 5.0) > 4.9` failed with
`assert 0.0 > 4.9`.

**Cause.** The shift is exactly 5.0, so the quantity is zero, not large. The
assertion was written as if it compared interval widths.

**Fix.** Compare the difference to 5.0 with a tolerance. This is the failure
mode that makes a test suite untrustworthy: an assertion whose intent and code
disagree.

## 10. Six-decimal parity as the actual bar

The brief asks for parity to six decimals. The tests demand 1e-12.

**Reason.** Two correct implementations of the same algebra agree at machine
precision. A tolerance of 1e-6 would pass a real defect of 1e-7 that is still a
bug. Measured worst divergence on the real data: **1.2e-15** across beta, its
standard error, R-squared, alpha, and the alpha p-value simultaneously.

Parity is also checked on a permuted sample, so agreement on one ordering of
the data cannot come from a shared coincidence.

## 11. Bootstrap wider than the t interval, and why that is right

**Observation.** The percentile bootstrap interval is wider than the classical
one for eight of the ten stocks. Measured ratios of bootstrap width to t-interval
width run from 0.860 (MSFT, narrower) to 1.228 (PEP, 22.8% wider). An earlier
draft of this note claimed a maximum of 7%; that figure was written from
impression rather than measured, and was corrected against the report.

**Diagnosis.** The gap is not monotone in beta: WMT at the lowest beta has a
1.10 ratio while MSFT at 0.945 is the only clear case of the bootstrap being
narrower. What the two intervals disagree on is residual shape, not level: the
classical interval assumes normal errors, and the resampling interval inherits
the actual skew and kurtosis.

**Decision.** Report both and do not pick a winner. The study's own coverage
simulation is the arbiter, and it is calibrated on a known-truth design rather
than on the historical sample.

**Withdrawn claim.** An earlier draft claimed that resampling factor and
response pairs together (a paired bootstrap) triples the beta variance. That
was an artifact of not conditioning on the resampled mean of the factor. The
claim was removed once the error was understood.

## 12. Reproducibility against a moving source

**Problem.** Both inputs are downloaded live. Yahoo and French both revise
history, so a rerun months later will not reproduce byte-identical artifacts.

**What was measured.** Across repeated downloads the factor file was
byte-identical, but Yahoo's adjusted closes moved: residuals shifted by up to
1.2e-06 between two fetches minutes apart. `results.md` hid this behind
four-decimal rounding. The PNGs did not, because they are drawn at full
precision, and two runs of the same code produced different images.

**Fix.** Prices are pinned to `data/prices.parquet` and loaded from there by
default. `--refresh-data` re-downloads and rewrites the pin deliberately, so a
refresh is a decision recorded in the diff rather than a side effect of running
the report. `cache_digest` hashes the frame's index, columns, and raw float64
values so the pin can be checked without trusting a timestamp.

**Note.** An earlier version of the report called `fetch_prices()` directly,
which silently bypassed the cache and left the bug in place. The report now
passes no panel and lets `load_dataset` resolve it, so there is one code path.

**Result.** Three fresh processes produce an identical `results.md`, and two
full runs produce PNGs with zero differing pixels out of 1,134,000 and
1,640,250.

## 13. Seeds that cannot collide

A single random stream shared by ten stocks ties every stock's draws to the
order of iteration. `np.random.SeedSequence(seed).spawn(10)` gives each ticker
its own child stream, so reordering or adding a ticker cannot move the numbers
reported for the others.

## 14. Gate command

`python -m market_betas.report --check` rebuilds the tables and exits non-zero
if a check fails: a beta outside its own interval, a NaN in the bootstrap
output, or an implausible out-of-sample R-squared. CI runs the same command, so
a published table cannot contradict its own numbers.
