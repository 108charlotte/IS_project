import pandas as pd
from pcrnn import DPredictiveCodingRNN
from train_pcrnn import train, make_x_y_windows, split_segments_to_tensor_pcrnn_format, get_x_y_batches
import torch
from sklearn.model_selection import train_test_split
from data_cleaning import cols_btw
import numpy as np
from models import NeuralNet
from train_test import train_nn

# copied from personality neural net training file, but adapted for this use case (pcrnn and nn need to train and test on the same splits)
def train_personality_model(character_identifier, epochs, batch_size, lr, report_every, with_print, train_df, val_df, test_df, random_seed=None): 
    if len(train_df) == 0 or len(val_df) == 0 or len(test_df) == 0:
        raise ValueError("One of the datasets is empty")

    ni_cols = cols_btw('NI01', 'NI16')
    pp01_cols = cols_btw('PP01_01', 'PP01_40')

    ni_train = [torch.tensor(row, dtype=torch.float32) for row in train_df[ni_cols].values]
    ni_val = [torch.tensor(row, dtype=torch.float32)for row in val_df[ni_cols].values]
    ni_test = [torch.tensor(row, dtype=torch.float32) for row in test_df[ni_cols].values]

    pp01_train = [torch.tensor(row, dtype=torch.float32) for row in train_df[pp01_cols].values]
    pp01_val = [torch.tensor(row, dtype=torch.float32)for row in val_df[pp01_cols].values]
    pp01_test = [torch.tensor(row, dtype=torch.float32) for row in test_df[pp01_cols].values]

    decision_cols = cols_btw('G101', 'G130')

    avg_decisions_train = [torch.tensor(x, dtype=torch.float32) for x in train_df[decision_cols].mean(axis=1).values] # averages across rows
    avg_decisions_val = [torch.tensor(x, dtype=torch.float32) for x in val_df[decision_cols].mean(axis=1).values]

    avg_decisions_test = [torch.tensor(x, dtype=torch.float32) for x in test_df[decision_cols].mean(axis=1).values]

    # for nn_2channel
    ni_train_tensor = torch.stack(ni_train) # now a 2D tensor
    pp01_train_tensor = torch.stack(pp01_train)
    combined_train = torch.cat((ni_train_tensor, pp01_train_tensor), dim=1)

    ni_val_tensor = torch.stack(ni_val)
    pp01_val_tensor = torch.stack(pp01_val)
    combined_val = torch.cat((ni_val_tensor, pp01_val_tensor), dim=1)

    match character_identifier: 
        case 'n': 
            model = NeuralNet(16)
            out = train_nn(model, ni_train, avg_decisions_train, ni_val, avg_decisions_val, n_epoch=epochs, n_batch_size=batch_size, learning_rate=lr, random_seed=random_seed, report_every=report_every, with_print=with_print)
        case 'p': 
            model = NeuralNet(40)
            out = train_nn(model, pp01_train, avg_decisions_train, pp01_val, avg_decisions_val, n_epoch=epochs, n_batch_size=batch_size, learning_rate=lr, random_seed=random_seed, report_every=report_every, with_print=with_print)
        case 'c': 
            model = NeuralNet(16+40)
            out = train_nn(model, combined_train, avg_decisions_train, combined_val, avg_decisions_val, n_epoch=epochs, n_batch_size=batch_size, learning_rate=lr, random_seed=random_seed, report_every=report_every, with_print=with_print)
        case _: 
            print(f"INVALID MODEL CHARACTER IDENTIFIER")
            out = {}

    return model, out, ni_test, pp01_test, ni_train, pp01_train, ni_val, pp01_val


# turn dataframe columns into relevant tensors
def format_decisions(df):
    player_decision_cols = cols_btw('G101', 'G130')
    player_decisions = df[player_decision_cols].copy()-1
    computer_decision_cols = cols_btw('CD_01', 'CD_30')
    computer_decisions = df[computer_decision_cols].copy()-1

    player_decision_tensors = []
    for i in range(len(player_decisions)): 
        player_decision_tensors.append(torch.tensor(player_decisions.iloc[i].values, dtype=torch.float32))

    computer_decision_tensors = []
    for i in range(len(computer_decisions)): 
        computer_decision_tensors.append(torch.tensor(computer_decisions.iloc[i].values, dtype=torch.float32))

    return computer_decision_tensors, player_decision_tensors

# adapted from pcrnn training file
def train_pcrnn(pcrnn, n_epochs, T_infer, eta_infer, eta_learn, batch_size, with_print, train_df, val_df, test_df, computer=False, random_seed=None, report_every=1): 
    all_trains = split_segments_to_tensor_pcrnn_format(format_decisions(train_df))
    all_vals = split_segments_to_tensor_pcrnn_format(format_decisions(val_df))
    all_tests = split_segments_to_tensor_pcrnn_format(format_decisions(test_df))

    train_x, train_y = get_x_y_batches(all_trains, batch_size)
    val_x, val_y = get_x_y_batches(all_vals, batch_size)
    test_x, test_y = get_x_y_batches(all_tests, batch_size) # TODO: add windows for test? 

    train_windows = [make_x_y_windows(x, y) for x, y in zip(train_x, train_y)]
    val_windows = [make_x_y_windows(x, y) for x, y in zip(val_x, val_y)]

    train_x = [item[0] for item in train_windows]
    train_y = [item[1] for item in train_windows]

    val_x = [item[0] for item in val_windows]
    val_y = [item[1] for item in val_windows]

    test_windows = [make_x_y_windows(x, y) for x, y in zip(test_x, test_y)]

    test_x = [item[0] for item in test_windows]
    test_y = [item[1] for item in test_windows]

    # flatten the y inside of each batch of train_y, and join all of those together (so that u can process together)
    val_targets = torch.cat([y.flatten() for y in val_y])
    train_targets = torch.cat([y.flatten() for y in train_y])
    train_mean = train_targets.mean()
    baseline_loss = torch.mean(torch.abs(val_targets - train_mean))

    test_targets = torch.cat([y.flatten() for y in test_y])
    baseline_test_loss = torch.mean(torch.abs(test_targets - train_mean))

    out = train(pcrnn, n_epochs, train_x, train_y, val_x, val_y, eta_infer, eta_learn, T_infer, with_print, report_every=report_every)

    return out, float(baseline_loss.item()), float(baseline_test_loss.item()), all_tests, train_x, train_y, val_x, val_y, test_x, test_y # so that I have both player and computer decisions; will be useful when testing


# NOTE: model for personality: combined model, trained for 10 epochs, with a batch size of 25 and learning rate of 0.005.
# NOTE: hyperparams for PCRNN: T_infer=20, eta_infer=0.1, eta_learn=0.01, num_epochs=20

# PERSONALITY & STRATEGY
# collecting the data
df = pd.read_csv("datasets/data_with_computer_decisions.csv")
train_df, val_test_df = train_test_split(df, test_size=0.3)
val_df, test_df = train_test_split(val_test_df, test_size=0.5)

# training the pcrnn
print("PCRNN training details: ")
report_every= int(input("Report every X epochs (must be an integer): "))

# automatically configured w/ best hyperparams
pcrnn_n_epochs = 20
pcrnn_T_infer = 20
pcrnn_eta_infer = 0.1
pcrnn_eta_learn = 0.01

print("\nPCRNN hyperparameters:")
print(f"Number of epochs for training: {pcrnn_n_epochs}")
print(f"T infer (number of inference loops): {pcrnn_T_infer}")
print(f"Inference rate: {pcrnn_eta_infer}")
print(f"Learning rate: {pcrnn_eta_learn}")

pcrnn_dims = [10 + 12, 12, 1]
pcrnn = DPredictiveCodingRNN(29, pcrnn_dims, 1) # 17 bc 2 decisions and then 15 latents
p_out, p_mean_baseline, p_baseline_test_loss, all_tests, train_x, train_y, val_x, val_y, test_x, test_y = train_pcrnn(pcrnn, pcrnn_n_epochs, pcrnn_T_infer, pcrnn_eta_infer, pcrnn_eta_learn, batch_size=5, train_df=train_df, val_df=val_df, test_df=test_df, with_print=True, report_every=report_every)


# training the best personality model
personality_model_input = 'c'
personality_epochs = 10
personality_learning_rate = 0.005
personality_batch_size = 25

print("\nPersonality hyperparameters:")
print(f"Input data: {personality_model_input} (combined)")
print(f"Number of epochs: {personality_epochs}")
print(f"Learning rate: {personality_learning_rate}")
print(f"Batch size: {personality_batch_size}")

personality_model, personality_out, personality_test_i, personality_test_r, personality_train_i, personality_train_r, personality_val_i, personality_val_r = train_personality_model(personality_model_input, personality_epochs,personality_batch_size, personality_learning_rate, report_every, True, train_df, val_df, test_df)

# getting best percentages btw the 2 models
personality_model.eval()

ni_cols = cols_btw('NI01', 'NI16')
pp01_cols = cols_btw('PP01_01', 'PP01_40')

percentages = [.05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95]
# establish which input the personality model uses in a variable I can use later
if personality_model_input == 'n': 
    personality_cols = ni_cols
elif personality_model_input == 'p': 
    personality_cols = pp01_cols
else: 
    personality_cols = ni_cols + pp01_cols

val_personality_input = val_df[personality_cols]
val_personality_tensors = []
for i in range(len(val_personality_input)): 
    val_personality_tensors.append(torch.tensor(val_personality_input.iloc[i].to_numpy(), dtype=torch.float32))

test_personality_input = test_df[personality_cols]
test_personality_tensors = []
for i in range(len(test_personality_input)): 
    test_personality_tensors.append(torch.tensor(test_personality_input.iloc[i].to_numpy(), dtype=torch.float32))


with torch.no_grad(): 
    val_preds_personality = [personality_model(val_tensor).squeeze() for val_tensor in val_personality_tensors]
    test_preds_personality = [personality_model(test_tensor).squeeze() for test_tensor in test_personality_tensors]

errors_for_percentages = []
accuracies_for_percentages = []

for p in percentages: 
    all_errors = []
    all_accuracies = []
    for i, item in enumerate(val_x): 
        pcrnn_val_preds = torch.stack(pcrnn.forward_test(item, pcrnn_T_infer, pcrnn_eta_infer)) # turn it into a tensor
        # getting corresponding personality predictions for each batch
        batch_start = i * 5 # batch size = 5
        batch_end = batch_start + item.shape[1] # len of item, bc the last one may not have all 5
        personality_batch_preds = torch.stack(val_preds_personality[batch_start:batch_end])
        # print(f"{personality_batch_preds.shape}, {pcrnn_val_preds.shape}")
        # personality preds shape: [5]
        # pcrnn preds shape: [25, 5, 1]
        personality_batch_preds = personality_batch_preds.unsqueeze(0).unsqueeze(2) # extra dimension out front, extra dimension out back
        # new personality preds shape: [1, 5, 1]
        weighted_predictions = pcrnn_val_preds * (1-p) + (personality_batch_preds * p)
        error = (weighted_predictions - val_y[i])**2 # makes a pytorch tensor
        all_errors.append(error.mean().item())
        predictions = weighted_predictions > 0.5
        actual_decisions = val_y[i] > 0.5
        accuracy = (predictions == actual_decisions).float().mean().item()
        all_accuracies.append(accuracy)
    errors_for_percentages.append(np.mean(all_errors))
    accuracies_for_percentages.append(np.mean(all_accuracies))

print("percentages and their errors: ")
for i, p in enumerate(percentages): 
    print(f"personality preds * {p}: {errors_for_percentages[i]:.5}, accuracy: {accuracies_for_percentages[i]*100:.5}%")

# testing
test = False
test = input("Would you like to test one of these models (y/n)? ") == 'y'
per = float(input("Which coefficient for personality? "))

all_errors = []
all_accuracies = []
for i, item in enumerate(val_x): 
    pcrnn_val_preds = torch.stack(pcrnn.forward_test(item, pcrnn_T_infer, pcrnn_eta_infer)) # turn it into a tensor
    # getting corresponding personality predictions for each batch
    batch_start = i * 5 # batch size = 5
    batch_end = batch_start + item.shape[1] # len of item, bc the last one may not have all 5
    personality_batch_preds = torch.stack(val_preds_personality[batch_start:batch_end])
    # print(f"{personality_batch_preds.shape}, {pcrnn_val_preds.shape}")
    # personality preds shape: [5]
    # pcrnn preds shape: [25, 5, 1]
    personality_batch_preds = personality_batch_preds.unsqueeze(0).unsqueeze(2) # extra dimension out front, extra dimension out back
    # new personality preds shape: [1, 5, 1]
    weighted_predictions = pcrnn_val_preds * (1-p) + (personality_batch_preds * p)
    error = (weighted_predictions - val_y[i])**2 # makes a pytorch tensor
    all_errors.append(error.mean().item())
    predictions = weighted_predictions > 0.5
    actual_decisions = val_y[i] > 0.5
    accuracy = (predictions == actual_decisions).float().mean().item()
    all_accuracies.append(accuracy)

print("Testing results: ")
print(f"Using personality coefficient {per}, ")
print(f"The average accuracy was {np.mean(all_accuracies)} (standard deviation of {np.std(all_accuracies)}), ")
print(f"and the average error was {np.mean(all_errors)} (standard deviation of {np.std(all_errors)})")

# NOTE: I can't combine emotion and strategy bc I don't have enough prisoner's dilemma data for the PCRNN to extract reliable strategy data (I use the past 5)