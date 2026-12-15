
import torch


def train_tiny_micrograd_mlp(
    inputs: torch.Tensor,
    targets: torch.Tensor,
    weights: list[torch.Tensor],
    biases: list[torch.Tensor],
    learning_rate: float,
    steps: int
) -> tuple:
    """
    Train a scalar-output MLP using manual backpropagation.

    Returns:
        predictions: Tensor of shape (B,)
        loss: Scalar tensor
        trained_weights: List of updated weight tensors
        trained_biases: List of updated bias tensors
        loss_history: List of scalar pre-update loss tensors
    """

    # Clone parameters to avoid modifying the original tensors.
    trained_weights = [w.clone() for w in weights]
    trained_biases = [b.clone() for b in biases]

    loss_history = []

    def forward(x):
        """
        Forward pass through all layers.
        Every layer uses tanh activation.
        """
        activations = [x]

        for w, b in zip(trained_weights, trained_biases):
            z = activations[-1] @ w.T + b
            h = torch.tanh(z)
            activations.append(h)

        return activations

    def calculate_loss(predictions):
        return torch.sum((predictions.squeeze(-1) - targets) ** 2)

    # Empty batch: no updates, zero loss.
    if inputs.shape[0] == 0:
        predictions = inputs.new_empty((0,))
        loss = inputs.new_zeros(())

        loss_history = [
        inputs.new_zeros(())
        for _ in range(steps)
        ]

        return predictions, loss, trained_weights, trained_biases, loss_history

    # Perform exactly `steps` full-batch gradient updates.
    for _ in range(steps):

        # Forward pass using current parameters.
        activations = forward(inputs)

        predictions = activations[-1]
        loss = calculate_loss(predictions)

        # Record loss BEFORE updating parameters.
        loss_history.append(loss.detach().clone())

        # Initial gradient of summed squared error.
        # Shape: (B, 1)
        delta = (
            2.0
            * (predictions - targets.unsqueeze(1))
            * (1.0 - predictions ** 2)
        )

        weight_grads = [None] * len(trained_weights)
        bias_grads = [None] * len(trained_biases)

        # Backpropagate from final layer to first layer.
        for layer in range(len(trained_weights) - 1, -1, -1):

            previous_activation = activations[layer]

            # Gradient of weight matrix.
            weight_grads[layer] = delta.T @ previous_activation

            # Gradient of bias vector.
            bias_grads[layer] = delta.sum(dim=0)

            # Propagate gradient to previous layer.
            if layer > 0:
                previous_output = activations[layer]

                delta = (
                    (delta @ trained_weights[layer])
                    * (1.0 - previous_output ** 2)
                )

        # Simultaneous gradient descent update.
        # All gradients were computed using the same old parameters.
        with torch.no_grad():
            for layer in range(len(trained_weights)):
                trained_weights[layer] -= (
                    learning_rate * weight_grads[layer]
                )

                trained_biases[layer] -= (
                    learning_rate * bias_grads[layer]
                )

    # Final forward pass using trained parameters.
    with torch.no_grad():
        final_activations = forward(inputs)

        final_predictions = final_activations[-1].squeeze(-1)
        final_loss = calculate_loss(final_activations[-1])

    return (
        final_predictions,
        final_loss,
        trained_weights,
        trained_biases,
        loss_history
    )
