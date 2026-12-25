# Assemble a Compact Dual-Head Network

A compact AlphaGo Zero network learns a common representation for selecting moves and evaluating positions. Sharing the expensive spatial processing lets the two objectives train the same features. The trunk, residual tower and prediction heads each have a different role in that representation.

## From board planes to features

The input channels encode observations such as stones at earlier turns. A padded $3\times3$ convolution maps them into the trunk's learned feature channels. Normalization and rectification give the first representation, $H_0$. Even with no residual blocks, both heads have this representation to work with.

## Depth expands the local context

A block takes its current representation $H$ and learns a correction $R(H)$ from two spatial convolutions. Its output at a coordinate is the rectified sum of the incoming feature and its correction. With two blocks, the second correction depends on the first block's output. Changing the order can change both the corrections and which activations survive.

Ignoring the influence of normalization statistics, a central feature after the initial convolution can see a $3\times3$ patch. One block adds two convolution layers, extending that local receptive field to $7\times7$ on a sufficiently large board. Padding keeps its centre aligned.

## The heads share a starting point

Each head mixes the final trunk channels at each location with its own pointwise weights. A policy channel count of two on a $3\times3$ board gives eighteen entries per board before projection to ten actions. The value head may have a different width. Its hidden projection and bounded scalar summarize the position from the player's perspective.

Each normalization layer measures its own channel statistics across batch and board positions. Those statistics change as features change, even when the number of channels stays fixed.

## Common mistakes to avoid

- **Bypassing the initial features.** An empty tower still includes the trunk projection.
- **Reusing the first shortcut.** Each block refines the representation entering that block.
- **Sharing normalization statistics.** Equal feature widths do not imply equal activation distributions.
- **Chaining the heads.** The value branch needs spatial features that policy logits no longer contain.