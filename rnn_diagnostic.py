import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

def collect_latents(pcrnn, x_batches, y_batches, T_infer, eta_infer):
    """
    Collect every hidden-layer representation.

    Returns:
        latents: dictionary mapping latent dimension to tensor
        targets: corresponding target labels
        inputs: original 10-dimensional input features
    """

    pcrnn.eval()

    # Hidden-layer dimensions, e.g. [12, 8, 4]
    layer_dims = list(pcrnn.pcn.dims[1:-1])

    if len(layer_dims) != len(set(layer_dims)):
        raise ValueError(
            "Latent dimensions must be unique to use dimension-based indexing."
        )

    all_latents = {dim: [] for dim in layer_dims}
    all_targets = []
    all_inputs = []

    with torch.no_grad():
        for x_batch, y_batch in zip(x_batches, y_batches):

            batch_size = x_batch.shape[1]

            # These are the intermediate latent activations supplied
            # as part of the PCN input.
            zero_activations = [
                torch.zeros(
                    batch_size,
                    dim,
                    device=x_batch.device,
                    dtype=x_batch.dtype
                )
                for dim in pcrnn.pcn.dims[1:-1]
            ]

            for i in range(len(x_batch)):

                # Original 10 input features + zero initial activations.
                x_input = torch.cat(
                    [x_batch[i]] + zero_activations,
                    dim=1
                )

                if x_input.shape[1] != pcrnn.pcn.dims[0]:
                    raise ValueError(
                        f"PCN input has {x_input.shape[1]} features, "
                        f"but the network expects {pcrnn.pcn.dims[0]}."
                    )

                all_inputs.append(x_batch[i][:, :10])

                inputs_latents, _, _, _ = pcrnn.pcn.inference(
                    T_infer,
                    x_input,
                    eta_infer
                )

                # Some inference implementations return the input state
                # as well as the inferred states. Taking the final N
                # states handles either convention.
                inferred_states = inputs_latents[1:-1]

                if len(inferred_states) != len(layer_dims):
                    raise ValueError(
                        "Inference returned fewer latent states than "
                        "the network has hidden layers."
                    )

                for dim, latent in zip(layer_dims, inferred_states):

                    if latent.shape[-1] != dim:
                        raise ValueError(
                            f"Expected a {dim}D latent, "
                            f"but inference returned {latent.shape}."
                        )

                    all_latents[dim].append(latent)

                all_targets.append(y_batch[i])

    # Join batches and timesteps.
    all_latents = {
        dim: torch.cat(layer_latents, dim=0)
        for dim, layer_latents in all_latents.items()
    }

    all_targets = torch.cat(all_targets, dim=0)
    all_inputs = torch.cat(all_inputs, dim=0)

    return all_latents, all_targets, all_inputs

import torch.nn as nn
import torch.nn.functional as F

def run_reconstruction_experiment(
    train_latents,
    train_inputs,
    val_latents,
    val_inputs,
    epochs=500,
    learning_rate=0.001
):
    latent_dim = train_latents.shape[-1]
    input_dim = train_inputs.shape[-1]

    if val_latents.shape[-1] != latent_dim:
        raise ValueError("Training and validation latent dimensions differ.")

    if train_latents.shape[0] != train_inputs.shape[0]:
        raise ValueError("Training latent and input sample counts differ.")

    if val_latents.shape[0] != val_inputs.shape[0]:
        raise ValueError("Validation latent and input sample counts differ.")

    device = train_latents.device
    dtype = train_latents.dtype

    # -------------------------
    # Mean baseline
    # -------------------------

    mean_prediction = train_inputs.mean(dim=0, keepdim=True)
    mean_prediction = mean_prediction.expand_as(val_inputs)

    mean_loss = F.mse_loss(
        mean_prediction,
        val_inputs
    ).item()

    # -------------------------
    # Linear decoder
    # -------------------------

    linear_decoder = nn.Linear(
        latent_dim,
        input_dim
    ).to(device=device, dtype=dtype)

    linear_optimizer = torch.optim.Adam(
        linear_decoder.parameters(),
        lr=learning_rate
    )

    for epoch in range(epochs):

        linear_decoder.train()

        reconstructed = linear_decoder(train_latents)

        loss = F.mse_loss(
            reconstructed,
            train_inputs
        )

        linear_optimizer.zero_grad()
        loss.backward()
        linear_optimizer.step()

    linear_decoder.eval()

    with torch.no_grad():

        linear_reconstruction = linear_decoder(val_latents)

        linear_loss = F.mse_loss(
            linear_reconstruction,
            val_inputs
        ).item()

    # -------------------------
    # Nonlinear decoder
    # -------------------------

    nonlinear_decoder = nn.Sequential(
        nn.Linear(latent_dim, 16),
        nn.ReLU(),
        nn.Linear(16, input_dim)
    ).to(device=device, dtype=dtype)

    nonlinear_optimizer = torch.optim.Adam(
        nonlinear_decoder.parameters(),
        lr=learning_rate
    )

    for epoch in range(epochs):

        nonlinear_decoder.train()

        reconstructed = nonlinear_decoder(train_latents)

        loss = F.mse_loss(
            reconstructed,
            train_inputs
        )

        nonlinear_optimizer.zero_grad()
        loss.backward()
        nonlinear_optimizer.step()

    nonlinear_decoder.eval()

    with torch.no_grad():

        nonlinear_reconstruction = nonlinear_decoder(val_latents)

        nonlinear_loss = F.mse_loss(
            nonlinear_reconstruction,
            val_inputs
        ).item()

    return {
        "latent_dim": latent_dim,
        "mean": mean_loss,
        "linear": linear_loss,
        "nonlinear": nonlinear_loss
    }

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score
)

def run_latent_classification_experiment(
    train_latents,
    train_targets,
    val_latents,
    val_targets
):
    X_train = train_latents.detach().cpu().numpy()
    y_train = train_targets.detach().cpu().numpy().ravel()

    X_val = val_latents.detach().cpu().numpy()
    y_val = val_targets.detach().cpu().numpy().ravel()

    clf = LogisticRegression(
        max_iter=2000,
        class_weight="balanced"
    )

    clf.fit(X_train, y_train)

    val_preds = clf.predict(X_val)

    results = {
        "latent_dim": train_latents.shape[-1],
        "accuracy": accuracy_score(y_val, val_preds),
        "balanced_accuracy": balanced_accuracy_score(y_val, val_preds)
    }

    if len(np.unique(y_val)) == 2 and len(clf.classes_) == 2:
        val_probs = clf.predict_proba(X_val)[:, 1]

        results["roc_auc"] = roc_auc_score(
            y_val,
            val_probs
        )
    else:
        results["roc_auc"] = float("nan")

    return results
def run_all_latent_experiments(
    pcrnn,
    train_x,
    train_y,
    val_x,
    val_y,
    T_infer,
    eta_infer
):

    # Get the actual hidden-layer dimensions from the architecture.
    latent_dims = list(pcrnn.pcn.dims[1:-1])

    print("\nLatent dimensions:", latent_dims)

    print("\nCollecting training latents...")

    train_latents, train_targets, train_inputs = collect_latents(
        pcrnn,
        train_x,
        train_y,
        T_infer,
        eta_infer
    )

    print("Collecting validation latents...")

    val_latents, val_targets, val_inputs = collect_latents(
        pcrnn,
        val_x,
        val_y,
        T_infer,
        eta_infer
    )

    # -------------------------
    # Check sample alignment
    # -------------------------

    assert len(train_targets) == len(train_inputs)
    assert len(val_targets) == len(val_inputs)

    assert len(train_targets) == next(iter(train_latents.values())).shape[0]
    assert len(val_targets) == next(iter(val_latents.values())).shape[0]

    print("\nLatent shapes:")

    for dim in latent_dims:
        print(f"Training {dim}D:", train_latents[dim].shape)
        print(f"Validation {dim}D:", val_latents[dim].shape)

    # -------------------------
    # Run experiments
    # -------------------------

    reconstruction_results = {}
    classification_results = {}

    for dim in latent_dims:

        print(f"\n{'=' * 40}")
        print(f"{dim}D reconstruction experiment")
        print(f"{'=' * 40}")

        reconstruction_results[dim] = run_reconstruction_experiment(
            train_latents[dim],
            train_inputs,
            val_latents[dim],
            val_inputs
        )

        print(reconstruction_results[dim])

        print(f"\n{dim}D classification experiment")

        classification_results[dim] = run_latent_classification_experiment(
            train_latents[dim],
            train_targets,
            val_latents[dim],
            val_targets
        )

        print(classification_results[dim])

    # -------------------------
    # Return all results
    # -------------------------

    results = {
        "train_latents": train_latents,
        "val_latents": val_latents,
        "train_targets": train_targets,
        "val_targets": val_targets,
        "train_inputs": train_inputs,
        "val_inputs": val_inputs,
        "reconstruction": reconstruction_results,
        "classification": classification_results
    }

    # Also provide dimension-specific keys for convenient access.
    for dim in latent_dims:

        results[f"train_{dim}d"] = train_latents[dim]
        results[f"val_{dim}d"] = val_latents[dim]

        results[f"reconstruction_{dim}d"] = reconstruction_results[dim]
        results[f"classification_{dim}d"] = classification_results[dim]

    return results