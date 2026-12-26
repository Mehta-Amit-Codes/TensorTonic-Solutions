# Initialize Legal MCTS Edge Statistics

When search first reaches a position, it has a network prediction but no simulations from that position. A **prior** assigns probability to each available move. Search keeps that prediction separate from the evidence it gathers later.

## Only playable moves compete

Suppose two legal moves have logits $2$ and $2$, while an illegal move has logit $1000$. The legal moves deserve equal halves of the probability. Including the third score in the denominator would leave almost no probability for either playable move.

A common shift leaves the ratio of any two exponential weights unchanged. Measuring scores relative to the largest legal score makes the largest legal weight one. This avoids huge exponentials and guarantees a positive denominator when at least one move is legal.

## A prediction is different from a visit

Each edge stores a prior $P$, a visit count $N$, a total value $W$ and a mean value $Q$. A prior near one can coexist with zero visits. The initial zero mean is a convention for an unvisited edge. After a visit, the mean summarizes actual evaluations.

Keeping all four arrays aligned with the action space makes the same index refer to the same move throughout search.

## Common mistakes to avoid

- **Deleting illegal slots.** Subsequent action indices would shift.
- **Masking after normalization.** The remaining priors may sum to less than one.
- **Shifting by an illegal maximum.** All legal exponential weights could underflow together.
- **Seeding visits from priors.** A prediction would count as evidence from play.