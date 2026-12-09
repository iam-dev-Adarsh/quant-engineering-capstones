# Engineering record

Defects and design forks found while building this pipeline. Several of these
produced numbers that looked fine, which is why each entry records how it was
caught.

## 1. The delivered prices are already split-adjusted

Step 3 asks for every daily move over 40%, explained as a split, a data error
or real news. The first audit found **zero** moves. That was not a clean
dataset: Yahoo back-adjusts the `close` field through every split, so AAPL
shows about 129 on 2020-08-31 rather than the roughly 500 it actually traded
at. The splits had been silently folded in.

**Fix.** `audit.as_traded_prices` multiplies every close before a split date by
that split factor, reconstructing what a trader would have seen. Six moves
reappear, each matching `1/factor - 1` to within 2%.

**Why it matters.** Trusting the delivered field would have produced an empty
table and an unearned claim that the data were clean.

## 2. FRED closed the connection without an Accept header

Every FRED download failed with `RemoteDisconnected` while Yahoo worked. The
cause was not the URL or the rate limit: FRED drops requests carrying a browser
`User-Agent` but no `Accept` header. Sending `Accept: text/csv,*/*` fixed it.

**Why it matters.** Three retries all failed identically, so retrying was never
going to work; the difference had to be found by comparing headers against an
earlier successful probe.

## 3. The truncation test could not catch a deleted shift

This is the most important entry. The brief expects the truncation test to fail
when the execution shift is deleted. Built as specified, **it passed.**

The reason is structural. Deleting the shift leaves the *signal* untouched:
momentum at month end t is still computed from data up to t. The shift only
changes which month return the book is multiplied by, so truncating at t drops
a forward return rather than altering any value dated at or before t. There is
nothing for a truncation check to see.

**Fix.** Two tests instead of one, each honest about what it covers:

- `truncation.check_truncation` catches signals that read later data. Verified
  by `leaky_signals`, which uses next month return and is rejected.
- `align.execution_timing_report` catches a book traded in its own month. It
  rebuilds each month book from scores truncated at increasingly earlier dates
  and checks the book could have been decided before it traded. Measured: 0
  violations with the shift, 120 without.

**An earlier attempt failed too.** The first version of the timing test
compared truncated *snapshots* rather than *books*, so it passed on a pipeline
with no shift. The snapshot only covered momentum, returns and volatility, none
of which the shift touches. The book had to be the thing compared.

## 4. Forward-fill turned calendar gaps into fake flat returns

BP.L and HSBA.L each needed 88 forward-filled cells against the NYSE calendar,
with a maximum gap of 2 days. Computing returns on the filled panel gave those
dates an exactly zero return, because a stale price divided by itself is 1.0.

**Fix.** Returns are computed per ticker on that ticker own trading days, then
aligning plus forward-fill is applied only to prices. A test asserts that no
filled date produces a flat return.

## 5. Pence versus dollars would have dominated every rank

LSE quotes arrive in `GBp`. FRED DEXUSUK is USD per pound. Applying the rate
without dividing by 100 puts BP.L near $630 instead of $6.30, which would make
it the top ranked stock for most of the sample for no economic reason.

**Fix.** Explicit `pence / 100 * rate` with a test that compares against an
independently computed value on a known date and asserts the result is not
roughly 100x the pence figure.

## 6. The book was 200% gross

`1.0 / top_n` on each leg gives 100% long and 100% short, so gross exposure was
2.0 rather than the 1.0 the docstring implied. Every return was doubled, and
the Sharpe was unchanged, so nothing looked obviously wrong.

**Fix.** `LEG_WEIGHT = 0.5` makes the intent explicit and gross exposure 1.0.
A test asserts gross 1.0, net 0.0 and exactly five names per side.

## 7. Wall-clock timing in a checked artifact

The report printed elapsed seconds, so `--check` failed on every run: the value
changes by milliseconds each time. An artifact that cannot be reproduced
cannot be checked.

**Fix.** The artifact records whether the run met a one-second budget, which is
stable, and the stopwatch value is not written. Three fresh runs now produce one
hash.

## 8. A duplicate test that shadowed itself

An edit left two functions with the same name. Python accepted it, ruff flagged
`F811`, and the first definition never ran. A test that silently does not run is
worse than no test.

**Fix.** Removed the stale definition; lint is now part of the gate precisely
because it catches this class of mistake.

## Verification standing behind the published numbers

| Check | Result |
|---|---|
| Tests | 16 pass |
| Lint | clean |
| `report --check` | exit 0 |
| Determinism | 3 fresh processes, one results.md hash |
| Truncation, clean pipeline | 20 of 20 cuts pass |
| Truncation, leaky momentum | rejected at the first cut |
| Timing, with shift | 0 violations |
| Timing, shift deleted | 120 violations |
| Pipeline runtime | under 0.1 s on cached files |

## What was not verified

- Transaction costs are not modelled. At monthly turnover on 20 names they
  would plausibly erase the entire 1.92% annual return.
- The 20 cut dates come from a fixed seed. A different seed would sample
  different dates, though the logic is seed independent.
- No sector or beta neutrality. The book is dollar neutral only, so part of the
  volatility is unwanted factor exposure.
