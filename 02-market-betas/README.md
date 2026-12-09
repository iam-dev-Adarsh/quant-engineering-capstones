# 02 - Market betas for ten real stocks

Status: design stage. The brief is frozen below; the implementation follows it.

## Question

A regression table for ten large US stocks giving each stock's beta and alpha
on the Fama-French market factor, and how sure we can be of both.

## Brief as specified

1. Download the monthly Fama/French three factors from Kenneth French's data
   library, plus ten years of monthly prices, adjusted for splits and
   dividends, for ten large NYSE and Nasdaq stocks.
2. Turn prices into monthly returns and subtract the risk-free rate from the
   factor file to get excess returns.
3. Fit each stock's beta on the market by least squares in NumPy, then check
   the slope, its standard error, and R-squared against statsmodels.
4. Put a 95% interval on each beta from the formula and from a bootstrap, and
   read each residual plot for outliers and changing spread.
5. Test whether each alpha differs from zero, then apply a Bonferroni
   correction across the ten stocks and report what survives.
6. Add the size and value factors, fit on the first eight years, and compare
   R-squared for one and three factors on the last two.

## Acceptance criterion

A table of the ten stocks with beta, both intervals, alpha's p-value before
and after Bonferroni, and out-of-sample R-squared for one and three factors,
with NumPy betas matching statsmodels to six decimal places.

## Open design notes

- Price source: Yahoo Finance monthly adjusted closes. Stooq is the named
  alternative in the brief but now serves a JavaScript challenge instead of
  CSV, so it is not usable from a script.
- Window and universe: to be fixed from the data actually available, then
  frozen and written into the README before results are generated.
