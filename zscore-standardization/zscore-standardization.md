# Implement z-Score Standardization

A delay of five minutes may be routine on one route and unusually long on another. A z-score expresses how far a value lies from its group's mean in units of that group's typical spread.

## Center and spread

For a group of $n$ observations $x_i$, let $\mu$ be their mean. The population standard deviation $\sigma$ measures the spread around that mean.

$$
\sigma=\sqrt{\frac{1}{n}\sum_{i=1}^n(x_i-\mu)^2}
$$

This exercise describes the group itself, so every observation contributes to the average squared deviation with weight $1/n$.

For a group with enough spread, the z-score of a reading $x$ is

$$
z=\frac{x-\mu}{\sigma}
$$

Positive scores lie above the mean, and negative scores lie below it. A score of 2 means two standard deviations above the mean. How unusual that is depends on the distribution.

## Two routes with the same average

Delays of 2 and 8 minutes have mean 5 and standard deviation 3. Their scores are $-1$ and $1$. Delays of 4 and 6 minutes also have mean 5, but their standard deviation is 1. They produce the same scores even though the second route varies less in minutes.

If each route occupies one column, axis 0 keeps the routes separate. Axis 1 compares entries within each row. A single list uses one mean and one standard deviation.

## When a slice has almost no spread

A constant slice has zero standard deviation. Even a very small spread can amplify measurement noise when used as a divisor.

Here a slice becomes all zeros when its standard deviation is **at most** $\varepsilon$. For readings 1.00 and 1.01, the mean is 1.005 and the standard deviation is 0.005. With a cutoff of 0.02 both scores are zero. Only slices above the cutoff have unit standard deviation after scaling.