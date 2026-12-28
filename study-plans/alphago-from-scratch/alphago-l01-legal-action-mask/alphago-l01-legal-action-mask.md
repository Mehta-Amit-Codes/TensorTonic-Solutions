# Build the Legal Go Action Mask

A search should spend its simulations on moves the player can actually make. The legal action mask describes those choices in the same order as the network's policy scores, including a final slot for passing.

## The position after capture decides suicide

An empty point surrounded by opponents can be playable. Imagine dropping a Black stone into the last liberty of a White group. White disappears and the newly emptied points next to Black supply liberties. Testing Black before that capture would reject a legal move.

Black might also connect to a friendly group whose only liberty lies several rows away. The survival test concerns the entire connected group containing the played stone. A group left without a liberty after captures makes the placement illegal here.

## Positional superko looks further back

A recapture can be safe locally and still repeat a board. Under **positional superko**, the colours occupying the intersections determine whether a board has appeared before. The identity of the next player and the number of moves do not distinguish two otherwise identical boards.

Consider a sequence of different boards $A,B,C$. A placement from $C$ that restores $A$ violates the rule even if its result differs from $B$. All candidates must be judged from the same starting position and against the same supplied history.

## Passing has its own rule

On a $3\times3$ board, actions zero through eight represent the intersections in row order. Action nine leaves the board unchanged. Passing remains available during play, even though that position might already appear in history. A finished game has no remaining actions.

## Common mistakes to avoid

- **Testing occupied points.** A stone already on the board blocks a placement there.
- **Checking suicide too early.** Removing opponents can free the new group.
- **Comparing only the last board.** A longer cycle can also violate superko.
- **Sharing trial changes.** A capture in one candidate can falsely open another point.
- **Allowing a final pass.** A terminal position has an entirely false mask.