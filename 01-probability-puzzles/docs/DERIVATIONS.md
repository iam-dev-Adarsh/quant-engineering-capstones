# Derivations

Each puzzle is solved in closed form before any simulation is written. The
functions in `src/probability_puzzles/exact.py` follow these arguments line for
line and return `Fraction` values, so the answers are exact rational numbers.

## 1. Poker flush

Event: five cards dealt from a 52-card deck all share one suit. A straight
flush counts as suited; this is the union of the poker ranks flush and straight
flush.

Choose the suit in 4 ways, then choose 5 of its 13 ranks. The denominator is the
number of unordered five-card hands:

```text
C(52, 5) = 2,598,960
4 * C(13, 5) = 4 * 1,287 = 5,148
5,148 / 2,598,960 = 33 / 16,660 = 0.0019807923...
```

Dealing each card independently with replacement would give `4 * (1/4)^5 =
1/256`, which is 97.2% too high. The simulation therefore deals without
replacement; see `docs/ENGINEERING.md`.

## 2. Positive test

A disease has prevalence `P(D) = 1/100`. A test has sensitivity
`P(+ | D) = 99/100` and specificity `P(- | not D) = 99/100`, so its false
positive rate is `P(+ | not D) = 1/100`.

Bayes' theorem:

```text
P(D | +) = P(+ | D) P(D) / [P(+ | D) P(D) + P(+ | not D) P(not D)]
         = (0.99 * 0.01) / (0.99 * 0.01 + 0.01 * 0.99)
         = 0.0099 / 0.0198
         = 1/2.
```

The base rate matters: at a 1% prevalence, true and false positives are equally
common.

## 3. Monty Hall

The first pick is correct with probability `1/3`; then sticking wins and
switching loses. It is wrong with probability `2/3`; the host must open the
other goat door, so the remaining unopened door holds the prize and switching
wins.

```text
P(win by switching) = P(first pick wrong) = 2/3.
P(win by sticking)  = P(first pick right) = 1/3.
```

The host's action carries information because the host never opens the prize
door and never opens the contestant's door.

## 4. Matching hats

Returning `n` hats uniformly at random is a uniformly random permutation. The
event that nobody receives their own hat is a derangement. Inclusion-exclusion
over the events `A_i` that person `i` gets their own hat gives

```text
D_n = sum_{k=0}^{n} (-1)^k C(n, k) (n - k)! = n! sum_{k=0}^{n} (-1)^k / k!.
```

For `n = 5`:

```text
D_5 = 120 - 120 + 60 - 20 + 5 - 1 = 44
P(no match) = 44 / 120 = 11 / 30 = 0.366666...
```

## 5. Shared birthday

For 23 people and a 365-day year, the complement is that every birthday is
distinct. The number of distinct assignments is a falling factorial:

```text
P(no shared birthday) = 365 * 364 * ... * 343 / 365^23
P(at least one match) = 1 - P(no shared birthday)
                      = 0.5072972343...
```

The exact reduced fraction is:

```text
38093904702297390785243708291056390518886454060947061
-----------------------------------------------------------------
75091883268515350125426207425223147563269805908203125
```

Both parts have 53 digits. `exact.shared_birthday()` returns this fraction, not
the decimal.

## 6. Gambler's ruin

A bettor starts at integer wealth `i = 10`, bets one unit at even odds, and
wins each bet with probability `p = 49/100`. Let `h(i)` be the probability of
reaching `N = 20` before hitting 0. First-step analysis gives

```text
h(i) = p h(i + 1) + q h(i - 1),   h(0) = 0,   h(N) = 1,   q = 1 - p.
```

For `p != q`, with `r = q/p`,

```text
h(i) = (1 - r^i) / (1 - r^N).
```

At `p = 1/2` the ratio is 0/0 and the limit is `i/N`; the code handles that
case separately. Substituting `p = 49/100`, `q = 51/100`, `i = 10`, `N = 20`:

```text
h(10) = 79,792,266,297,612,001 / 198,834,690,125,225,002
      = 0.401299523...
```

The per-bet expected value is `2p - 1 = -1/50`, so the drift is negative and
the hitting probability is below the fair-game value of `1/2`.

## 7. Broken stick

Two independent uniform cut points produce three pieces. Write the smaller cut
as `u` and the larger as `v`, so the pieces are `u`, `v - u`, and `1 - v`.

A non-degenerate triangle exists exactly when every piece is shorter than `1/2`:

```text
u < 1/2,   v > 1/2,   v - u < 1/2.
```

In the unit square of cut pairs this region is a triangle of area `1/8`. The
joint density of the order statistics `(u, v)` is 2, not 1, so the probability
is `2 * 1/8 = 1/4`. The density factor is the step most informal treatments
leave out.

## 8. Three points in a semicircle

For `n` independent uniform points on a circle, the probability that all lie in
some semicircle is `n / 2^(n-1)`.

Call point `i` a candidate start if every other point lies in the clockwise
semicircle beginning at `i`. That event has probability `(1/2)^(n-1)`. When the
points fit in some semicircle, exactly one candidate start exists almost surely,
so the events are disjoint and their probabilities add:

```text
P = n * (1/2)^(n-1) = n / 2^(n-1).
For n = 3: P = 3 / 4.
```

Equivalently, three points fit in a semicircle exactly when the largest circular
gap between consecutive points is at least `1/2`. The simulation tests that gap
condition directly.

## 9. Coupon collector

There are `n = 6` equally likely coupons. After `k` distinct coupons have been
seen, the chance that the next box is new is `(n - k)/n`, so the expected wait
for the next new coupon is `n/(n-k)`. Linearity of expectation needs no
independence of the waits:

```text
E[T] = sum_{k=0}^{n-1} n/(n-k) = n * H_n.
For n = 6: E[T] = 6 * (1 + 1/2 + 1/3 + 1/4 + 1/5 + 1/6)
               = 6 * 49/20 = 147/10 = 14.7.
```

This puzzle is an expectation, so its test compares the simulated mean against
14.7 using the standard error of the mean.

## 10. Craps pass line

On the come-out roll, 7 or 11 wins (`8/36`) and 2, 3, or 12 loses (`4/36`). Any
other total becomes the point. A point of `t` wins if `t` repeats before 7:

```text
P(win on point t) = ways(t) / (ways(t) + 6),
```

because 7 has six ways. The point probabilities are 3/36 for 4 and 10, 4/36 for
5 and 9, and 5/36 for 6 and 8:

```text
P(win) = 8/36
       + 2 * [ (3/36)(3/9) + (4/36)(4/10) + (5/36)(5/11) ]
       = 8/36 + 134/495
       = 244/495 = 0.492929...
```

The pass line is a losing bet in expectation on a fair table.

## Standard errors used by the tests

For a Bernoulli event with estimated probability `p_hat` over `n` independent
trials:

```text
SE = sqrt(p_hat * (1 - p_hat) / n).
```

For a sample mean, as in the coupon collector:

```text
SE = sample_std / sqrt(n).
```

For the positive-test posterior the sample is the set of positive tests, so its
`SE` uses the number of positives. The total population is not the effective
sample size for a conditional probability.

A test passes when `|estimate - exact| <= 3 * SE`. This is a statistical check,
not a proof: the derivation is exact and the simulation is independent evidence
that the two agree at the precision the sample supports.
