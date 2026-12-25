# Find a Go Group and Its Liberties

A Go stone can survive even when all four of its immediate neighbours are occupied. Its fate depends on whether any stone connected to it still touches an empty intersection. These shared escape points are called **liberties**.

## Stones live as groups

A connection follows stones of the same colour along rows and columns. It can turn corners and wind around opposing stones. The whole connected group shares the same liberties, so starting from any member should lead to the same two collections of points.

An empty intersection ends a connection. Two groups can share a liberty without belonging to each other. If their owner fills that gap, the groups may join.

## A liberty can touch two stones

Imagine a corner with Black stones at $(0,0)$, $(0,1)$ and $(1,0)$ on an otherwise empty board of side three. The corner stone touches no empty point, yet its group has three liberties.

The two outer stones both touch $(1,1)$. Each also touches one more empty point, at $(0,2)$ or $(2,0)$. Counting empty neighbours separately gives four contacts with only three distinct intersections.

## Common mistakes to avoid

- **Diagonal connections.** Corner contact alone does not join stones.
- **Crossing empty points.** A liberty marks the boundary of a group.
- **Counting the board edge.** Only intersections on the board can provide liberties.
- **Double counting.** Filling one shared point removes just one liberty.