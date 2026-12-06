# this file includes functions written by ChatGPT to calculate majority class and average class baselines to compare model losses to actual losses and model accuracies to average accuracies

import torch

def get_majority_baseline(train_targets, val_targets):
    train_targets = torch.as_tensor(train_targets, dtype=torch.float32)
    val_targets = torch.as_tensor(val_targets, dtype=torch.float32)

    # Find the most common class in the training set
    majority_class = torch.mode(train_targets).values

    # Predict that class for every validation example
    predictions = torch.full_like(val_targets, majority_class.item())

    # Calculate validation MSE
    mse = torch.mean((val_targets - predictions) ** 2)

    return float(mse.item())

def get_majority_baseline_accuracy(train_targets, val_targets): 
    train_targets = torch.as_tensor(
        train_targets, dtype=torch.float32
    ).flatten()

    val_targets = torch.as_tensor(
        val_targets, dtype=torch.float32
    ).flatten()

    # Find the most common training label
    majority_class = torch.mode(train_targets).values

    # Predict that label for every validation example
    predictions = torch.full_like(val_targets, majority_class.item())

    # Calculate accuracy
    accuracy = (predictions == val_targets).float().mean()

    return float(accuracy.item())

def get_avg_baseline(train_targets, val_targets):
    train_targets = torch.as_tensor(train_targets, dtype=torch.float32)-1
    val_targets = torch.as_tensor(val_targets, dtype=torch.float32)-1

    baseline_pred = train_targets.mean()
    baseline_mse = ((val_targets - baseline_pred) ** 2).mean()

    # print("Baseline validation MSE:", baseline_mse.item())
    return float(baseline_mse.item())