# Derivations

Formulas used in the code, derived rather than cited, so each one can be checked
against the implementation.

## 1. EWMA as an exponentially weighted average

The recursion is

```
v[t+1] = lambda * v[t] + (1 - lambda) * r[t]^2
```

Unrolling it:

```
v[t+1] = (1 - lambda) * sum over j >= 0 of lambda^j * r[t-j]^2
         + lambda^(t+1) * v[0]
```

The weights sum to 1 in the limit, and the seed term dies at rate `lambda^(t+1)`.
At `lambda = 0.94` the weight on the previous day is 6% and the half-life is
`log(0.5) / log(0.94) = 11.2` days, which is why EWMA reacts to shocks faster than
a 20-day window, whose implicit weighting is roughly uniform.

The seed is the sample variance of the first 20 returns. Seeding with `r[0]^2`
instead would inject a single day into the level of the entire series.

## 2. QLIKE and why it is the right loss for variance

With forecast `v` and proxy `r^2`:

```
QLIKE(v, r^2) = r^2 / v - log(r^2 / v) - 1
```

Writing `x = r^2 / v`, the loss is `x - log(x) - 1`, which is zero only at `x = 1`
and positive otherwise because `log(x) <= x - 1` for all `x > 0`. So the loss is
minimised exactly when the forecast equals the proxy.

Why prefer it to squared error: the proxy `r^2` is a noisy estimate of the true
variance, and the two losses respond to that noise differently. Patton (2011) shows
that a loss is robust to using `r^2` in place of the unobservable variance when its
expected value is minimised at the true forecast regardless of the noise. QLIKE has
this property. Squared error is minimised at the conditional mean of the proxy, so
it ranks models by how well they reproduce the noisy target rather than the
variance itself.

QLIKE also punishes under-forecasting asymmetrically: for a large `r^2`, the term
`r^2 / v` grows without bound as `v` approaches zero, while over-forecasting a
quiet day costs only a slowly growing `log` term. That matches the practical
concern, where understating risk is the expensive error.

The code computes the ratio form explicitly so a unit error cannot cancel out.

## 3. Skill score

```
skill = 1 - loss / loss_baseline
```

Zero means the forecast matched the baseline, positive means it improved on it,
and negative means it lost. This is why the baseline row reports exactly zero.

## 4. Variance ratio

For returns with `q`-th order autocorrelation `rho_q`, the ratio of the `k`-period
variance to `k` times the one-period variance following Lo and MacKinlay is

```
VR(k) = 1 + 2 * sum over q = 1..k-1 of (1 - q/k) * rho_q
```

Under a random walk every `rho_q = 0` and `VR(k) = 1`. Mean reversion gives
negative autocorrelation and `VR(k) < 1`; momentum gives `VR(k) > 1`.

Because the estimator sums overlapping `k`-period returns whose variance is `k`
times the one-period variance under the null, the summed-window variance must be
divided by `k` times the one-period variance. Omitting that `k` was the bug
recorded in ENGINEERING.md.

The robust z statistic uses the delta-method variance

```
delta = sum(r_i^4) / (sum(r_i^2))^2,   z = (VR - 1) / sqrt(2 * (k - 1) * delta)
```

which allows for heteroskedasticity. The closed form for an AR(1) with coefficient
`phi` substituted into the first equation gives `VR(2) = (1 + phi) / 2`, which the
test suite checks against simulated data at every horizon.

## 5. GARCH(1,1)

```
sigma^2[t+1] = omega + alpha * r[t]^2 + beta * sigma^2[t]
```

The unconditional variance follows by taking expectations and solving
`E[sigma^2] = omega + (alpha + beta) * E[sigma^2]`, giving
`omega / (1 - alpha - beta)`, finite only when `alpha + beta < 1`. The sum is the
persistence: a shock decays at rate `alpha + beta` per day, with half-life
`log(0.5) / log(alpha + beta)`.

The fit is by maximum likelihood with the mean fixed at zero. Daily returns have a
mean roughly a hundredth of their standard deviation, so estimating it adds a
parameter that absorbs nothing, and fixing it keeps the comparison about variance.
Returns are scaled by 100 before fitting because the optimiser is poorly
conditioned on values of order 1e-4, then the variance parameters are divided by
10,000 to convert back.

An integrated fit with `alpha + beta = 1` has no finite unconditional variance, so
the recursion is seeded from the sample variance instead.

## 6. Why the leakage test has the shape it does

A forecast for day `t` is a function of `r[0..t-1]`. Perturbing `r[t0]` must
therefore leave every forecast dated `t <= t0` unchanged and may change every
forecast dated `t > t0`. The test asserts that the first changed forecast is
strictly later than the perturbed day, which fails on any off-by-one, on any
accidentally too-short window, and on a refit that sees the current month.

Running the same assertion against a deliberately leaky forecaster is what
separates a test from a formality.

## 7. Why the two losses pick different winners here

MSE over `N` days is `(1/N) * sum (r_t^2 - v_t)^2`. With excess kurtosis of 14, a
handful of days contribute almost all of it, so the ranking is driven by behaviour
in a few crises. QLIKE is a function of the ratio `r^2 / v`, so a large `r^2` is
judged relative to the forecast rather than on its absolute scale, and the
asymmetry makes responsiveness matter more than level.

GARCH wins MSE while EWMA wins QLIKE because GARCH mean-reverts toward a long-run
level, keeping it close to the typical day, while EWMA's 11-day half-life adapts
faster to a shock.
