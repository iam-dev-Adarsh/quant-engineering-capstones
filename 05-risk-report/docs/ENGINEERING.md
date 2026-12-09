# Engineering record

Defects found while building this report. Each entry records how it was caught,
because several produced plausible numbers that were quietly wrong.

## 1. Risk parity collapsed to equal weight and reported success

The first solver minimised `-sum(log(x))` subject to an equality constraint on
portfolio variance. It returned `success: True` with weights of exactly 1/8.

The reason is that the objective was constant along the constraint: every
feasible point had the same value, so the optimiser had nothing to optimise and
stopped at its starting point, which was equal weight. The risk shares came back
up to **10.6 points** off target with the solver reporting success.

**Fix.** The Spinu formulation, `minimise 0.5 x cov x - sum(log x)` over
`x > 0` with no equality constraint, which is strictly convex and has a unique
interior solution.

**Why it mattered.** A convergent solver reporting an optimal answer is exactly
the output a badly-checked backtest would publish.

## 2. A `compared = 0` look-ahead check that reported a pass

The truncation check wrapped each rebuild in `except ValueError: continue`.
A argument-orientation bug made every single cut raise, so all 12 were skipped,
and the function returned zero mismatches: a clean sheet from an empty test.

**Fix.** The check now raises when it has compared nothing, and records how many
cuts were skipped. It compares 48 weights and reports the count in the artifact
so a future reader can see the check did work.

**Why it mattered.** This is the failure mode that makes leakage tests useless in
practice: they fail open.

## 3. The correlation-matrix shortcut solved the wrong problem

To improve conditioning the solver was moved onto the correlation matrix,
dividing by the outer product of the volatilities. Risk shares are invariant to
*scalar* rescaling, and it is tempting to assume the same holds here. It does
not: the outer product is a matrix, not a scalar, so weights that equalise risk
on the correlation matrix do not equalise it on the covariance matrix.

Measured on this data, the resulting worst deviation was **15.9 points** against
a 1-point tolerance, so the acceptance criterion would have failed every month
had the verification been pointed at the right matrix.

**Fix.** Solve on the covariance matrix and verify against the same matrix.
Worst deviation is now 5.3e-06 points.

**A second, smaller error in the same area.** The verification initially divided
by portfolio volatility a second time, double-normalising the contributions,
which made every month appear to fail by a wide margin. The Euler decomposition
was checked directly before the fix was believed.

## 4. The verification was wrong three times before the code was

Chasing the risk parity criterion, the failure was diagnosed as a normalisation
issue, then as a solver-tolerance issue, then as a scaling issue. Each was
wrong. Only after printing the analytic gradient against a numerical one, and
the shares on both matrices, did the actual cause appear: the objective and the
check were operating on different matrices.

**Lesson recorded.** Verification code needs as much scrutiny as the code it
checks. An assertion that fails everywhere is as suspicious as one that passes
everywhere.

## 5. `ABNORMAL` from L-BFGS-B on three 2009 windows

Three risk parity solves in mid-2009 returned `ABNORMAL` with no usable weights.
Those months have unusually quiet bond volatility (IEF annualised at 0.68%), not
singular matrices: the condition number was around 900-1000.

Probing start points showed the fix was not the tolerance. From an
**inverse-volatility start** the solver failed at every tolerance; from
**ones** it converged at every tolerance, reaching an identical answer. The
result was always right; the path was not.

**Fix.** Try ones first, fall back to inverse volatility, and verify the shares
afterwards rather than trusting `success`. Zero failures across 241 months.

## 6. `urlopen` treated the timeout as a request body

`urllib.request.urlopen(request, timeout)` passes `timeout` positionally into
the `data` parameter, producing `message_body should be a bytes-like object`.

**Fix.** `urlopen(request, timeout=timeout)`. Trivial, but the traceback points
into `http.client` rather than at the call site.

## 7. A rebalance filter that silently returned no dates

`returns.loc[:stamp].notna().all(axis=None)` was meant to check that enough
clean history existed. `loc[:stamp]` already truncates, but `.all()` over the
whole frame was left in place from an earlier draft that did not. Combined with
`>=` rather than `>`, the first rebalance date was excluded and the whole
backtest ran on nothing.

**Fix.** Count returns strictly before the decision date and compare with `>`.

## 8. Stress windows validated against known history

The stress numbers are only meaningful if the window boundaries are right. They
were checked against single-ETF returns: SPY -41.80% and VNQ -59.69% from
September 2008 to February 2009, with TLT +10.78% and GLD +13.36%; March 2020
SPY -12.49%, VNQ -19.39%, TLT +6.38%. These match the historical record, which
confirms the windows and the price data together.

## Verification standing behind the published numbers

| Check | Result |
|---|---|
| Tests | 19 pass on Windows and on Ubuntu 24.04 |
| Lint | clean |
| `report --check` | exit 0 |
| Determinism | 3 fresh processes, one results.md hash |
| Weights from earlier prices only | 48 compared, 0 changed |
| Control: decision day included | 36 changed, caught |
| Risk parity share, every month | worst 5.3e-06 points off 12.5% |
| Control: same check on equal weight | up to 27 points off, rejected |
| Stress windows | match known single-ETF history |

## 9. The optimiser's status flag contradicted its own answer

Continuous integration failed on a test that had passed for weeks, with
`ValueError: risk parity failed from every starting point`.

**Cause.** `risk_budget` accepted a solution only when L-BFGS-B set
`success=True`. On a matrix whose first starting point is already the answer,
the line search has nothing to improve, cannot satisfy `ftol=1e-15`, and
returns `ABNORMAL`. Both starts failed that way and the function raised, while
the weights it discarded were correct to machine precision.

**Why it appeared only on CI.** The Windows machine ran SciPy 1.17.1; the
runner installed 1.18.1. The optimum and the stopping rule are the same; the
status the two versions report for the same point is not.

**Fix.** Judge the result by the risk shares, which are the definition of the
portfolio, and keep the best attempt across both starts. The status flag no
longer has a veto. A flag describes the search; the shares describe the answer.

**Reproduced** in WSL Ubuntu 24.04 with Python 3.12.3 and SciPy 1.18.1, the
same base image as the runner, then fixed and re-run there.

**Note.** `artifacts/results.md` hashes identically before and after the
change. No published number moved; only the willingness to raise changed.
## What was not verified

- No transaction costs, so the returns are gross.
- Only one covariance window length (252 days) is reported.
- Stressed VaR is Gaussian by necessity; historical tails are fatter.
- The risk parity check is definitional and cannot validate the covariance
  estimate. The no-look-ahead check is the one that guards against leakage.