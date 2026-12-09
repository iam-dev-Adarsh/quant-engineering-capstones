# Derivations

Every number the study reports, and where it comes from. Notation throughout:

- `n` observations indexed by month, `k` fitted parameters including the intercept.
- `y` the excess return vector, `X` the `n x k` design with an intercept column.
- `b` the coefficient vector, `e = y - Xb` the residuals, `s2 = e'e / (n - k)`.

## 1. The least-squares estimate

For beta on a single market factor the design is `X = [1, x]`, so the slope has
a closed form:

```text
beta = sum((x_i - xbar)(y_i - ybar)) / sum((x_i - xbar)^2)
alpha = ybar - beta * xbar
```

The code solves the general problem with `np.linalg.lstsq`, which uses a QR or
SVD path, rather than forming `(X'X)^-1 X'y`. Both give the same answer in exact
arithmetic; the normal equations square the condition number of `X`, so the
direct solve keeps more of the available precision.

The closed form is used only inside the bootstrap, where it is applied to
thousands of small problems at once through NumPy broadcasting.

## 2. Standard errors

```text
cov(b) = s2 * (X'X)^-1
se(b_j) = sqrt(cov(b)_jj)
```

The degrees of freedom are `n - k`, not `n`. Dividing by `n` understates `s2`
by a factor `n / (n - k)`, making every standard error too small by its square
root. With `n = 249` and `k = 2` the error is about 0.4%, which is invisible in
a table rounded to three decimals but larger than the 1e-12 parity tolerance the
tests enforce.

## 3. The t statistic and the alpha test

```text
t_j = b_j / se(b_j)   with   n - k   degrees of freedom
p_j = 2 * P(T > |t_j|)
```

The null for the intercept is that the stock earns no excess return beyond what
its market exposure explains. That is a statement about priced risk: if the
single-factor model is the right model, alpha should be zero on average.

The test assumes residuals are independent, homoscedastic, and normal. Section 7
of the engineering notes documents where each of these fails.

## 4. Goodness of fit

```text
SSE = e'e
SST = sum((y_i - ybar)^2)
R2  = 1 - SSE / SST
R2_adj = 1 - (SSE / (n - k)) / (SST / (n - 1))
```

The adjusted form divides by degrees of freedom on both sides, so it can and
does fall when a factor earns less than a parameter's worth of fit.

## 5. The two beta intervals

**Classical.**

```text
beta_hat +- t_{n-k, (1+level)/2} * se(beta_hat)
```

Exact when errors are normal and independent. Symmetric by construction, which
is a weakness for a ratio-like statistic whose sampling distribution can be
skewed.

**Wild bootstrap.** Keep `X` fixed, treat `y_hat = Xb` as the signal, and
rebuild a response with random signs on the residuals:

```text
y*_i = y_hat_i + w_i * e_i,    w_i in {-1, +1} with equal probability
```

Refit, record `beta*`, and repeat. The percentile interval takes the empirical
quantiles of the `beta*` collection.

Holding the factors fixed is deliberate. Resampling `x` alongside `y` adds
variability from redrawing the market factor, which is not the source of
uncertainty being measured: the question is how precisely this sample pins down
beta, not how much the answer would move if the century of market history were
resampled.

The Rademacher weights have mean zero and variance one, so `E[y*] = y_hat` and
`Var(y*) = s2`. They preserve the first two moments of the residual
distribution without assuming any shape for it.

## 6. Bonferroni and the family-wise error rate

Testing `m` hypotheses at level `alpha` gives a false positive with probability
up to `1 - (1 - alpha)^m`, which is 40% at `alpha = 0.05` and `m = 10`. Testing
each hypothesis at `alpha / m` bounds that at `alpha` by Boole's inequality:

```text
P(any false positive) = P(union of rejections) <= sum P(rejection) <= m * alpha / m = alpha
```

The price is power. A real alpha whose p-value is 0.02 loses to a threshold of
0.005, which is exactly what happens to MCD and WMT in this study.

Bonferroni is conservative when the tests are positively correlated. Alphas of
large-caps measured against the same market factor are strongly correlated
through a shared factor, so the true family-wise error is below 5% and the
number of survivors is a floor.

## 7. Out-of-sample R-squared

Fit on the first `n - h` months, predict the last `h`:

```text
R2_oos = 1 - sum_{test} (y_i - y_hat_i)^2 / sum_{test} (y_i - ybar_test)^2
```

The denominator uses the test window's own mean, not the training mean. That
makes it an honest comparison against the best constant predictor available
with hindsight, and it is why the statistic is unbounded below. In-sample
R-squared cannot distinguish a model that generalizes from one that has
memorized, because both are fitted and scored on the same points.

## 8. Why the in-sample gain is guaranteed and the out-of-sample gain is not

Nesting a model can only lower the fitted sum of squares, so in-sample
R-squared rises whenever a factor is added, whatever that factor contains. A
column of random noise raises in-sample R-squared with probability one.

Out of sample, the same added parameters enter the prediction multiplied by
coefficients estimated with error. The expected extra error from `p` unnecessary
parameters scales like `p * s2 / n` in prediction variance, while the benefit
is whatever genuine explanatory power the factors carry on the new window. The
study finds the first effect dominating for six of ten stocks.

## 9. Residual diagnostics

The Jarque-Bera statistic uses sample skewness `S` and excess kurtosis `K`:

```text
JB = n / 6 * (S^2 + K^2 / 4)   approx   chi^2 with 2 degrees of freedom
```

It is reported for description only. The t tests are not corrected for the
non-normality it detects, which is one reason the bootstrap interval exists and
the coverage study exists.
