from pcrnn import DPredictiveCodingRNN
import pandas as pd
from data_cleaning import cols_btw
import torch
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import numpy as np
from visualization import display_pcrnn_results
from baseline_functions import get_majority_baseline_accuracy
from rnn_diagnostic import run_all_latent_experiments

batch_size = 5 # needed for splitting data
pcn_dims = [10 + 12, 12, 1]

# creating x and y batches w/ size batch_size
df = pd.read_csv("datasets/data_with_computer_decisions.csv")
player_decision_cols = cols_btw('G101', 'G130')
player_decisions = df[player_decision_cols]
player_decisions -= 1 # want decisions represented as 0 or 1, not 1 or 2

computer_decision_cols = cols_btw('CD_01', 'CD_30')
computer_decisions = df[computer_decision_cols]
computer_decisions -= 1 # want decisions represented as 0 or 1, not 1 or 2

def make_x_y_windows(x_batch, y_batch, w_len=5): # for PCRNN input, creates windows of the past 5 decisions to pass as input to each pcrnn layer
    # 1st dimension of x_batch is decision number, next is sample (adding these together creates batches)
    x_windows, y_windows = [], []
    for i in range(x_batch.shape[0]-w_len+1): # i goes from 0 to 29-w_len
        five_decision_batch = x_batch[i:i+w_len] # dims: w_len by batch size by 2; gives player and computer decisions for i:i+1_len
        # keep each 2 decisions next to each other (like if you were to push the 2 datasets together, interlocking them)
        # first, dim 1 needs to be batch, dim 2 needs to be 5, and dim 3 should be 2 - so that they're next to each other, and then flatten starting at dim=1 into dim=2
        five_decision_batch = five_decision_batch.permute(1, 0, 2)
        five_decision_batch = five_decision_batch.flatten(start_dim=1)

        x_windows.append(five_decision_batch) # doesn't include the last decision: the next player decision - TODO: make sure that everything is ordered right for this
        y_windows.append(y_batch[i+w_len-1]) # next thing after i+w_len

    return torch.stack(x_windows), torch.stack(y_windows)

player_decision_tensors = []
for i in range(len(player_decisions)): 
    player_decision_tensors.append(torch.tensor(player_decisions.iloc[i].values))

computer_decision_tensors = []
for i in range(len(computer_decisions)): 
    computer_decision_tensors.append(torch.tensor(computer_decisions.iloc[i].values))

def split_into_train_val_test(to_split, test_size=0.1, val_size=0.1, random_seed=None): # pass in an list of lists
    split_data = train_test_split(*to_split, test_size=test_size+val_size, random_state=random_seed)
    train = split_data[::2]
    test_val = split_data[1::2]
    split_test_val = train_test_split(*test_val, test_size=test_size/(test_size + val_size), random_state=random_seed)
    val = split_test_val[::2]
    test = split_test_val[1::2]
    return train, val, test

all_trains, all_vals, all_tests = split_into_train_val_test((computer_decision_tensors, player_decision_tensors))

# structure of all_trains: 
# - 1st dimension (tuple) is cd versus pd
# - 2nd dimension (list of tensors) are scenarios (these comprise batches)
# - 3rd dimension (tensors) are sequences of decisions

# x_batch (and therefore also all_trains) needs to have the format: d1 is step, d2 is sequence of timesteps, d3 is player decision + computer decision

def split_segments_to_tensor_pcrnn_format(split_segment): 
    # first, I need to stack pd and cd separately into their own tensors
    result = [torch.stack(decision_type) for decision_type in split_segment]
    # next, combine cd and pd into tensor dimensions
    result = torch.stack(result).float() # so its the right type for the rnn
    result = result.permute(2, 1, 0)
    return result

def get_x_y_batches(data, b, w_len=5): # b is batch size
    x_batches = [data[:-1, i:i+b, :] for i in range(0, data.shape[1], b)] # purposefully doesn't include the last decision
    y_batches = [data[1:, i:i+b, 1:] for i in range(0, data.shape[1], b)] # purposefully doesn't include the first decision or computer decisions (only player decisions)
    return x_batches, y_batches

def train(pcrnn, n_epochs, x_batches, y_batches, x_val, y_val, eta_infer, eta_learn, T_infer, with_print=True, report_every=1): 
    pcrnn.train()
    error_history, gm_error_history = {'infer': [], 'learn': []}, {'infer': [], 'learn': []}
    all_val_errors, all_accuracies = [], []

    for epoch in range(n_epochs): 
        ep_e_infer, ep_gme_infer, ep_e_learn, ep_gme_learn = [], [], [], []

        # training
        for x_batch, y_batch in zip(x_batches, y_batches): 
            e_latents, gme_latents, e_learn, gme_learn = pcrnn.forward_train(x_batch, y_batch, T_infer, eta_infer, eta_learn)
            
            ep_e_infer.append(e_latents)
            ep_gme_infer.append(gme_latents)
            ep_e_learn.append(e_learn)
            ep_gme_learn.append(gme_learn)
        
        error_history['infer'].append(np.mean(ep_e_infer))
        gm_error_history['infer'].append(np.mean(ep_gme_infer))
        error_history['learn'].append(np.mean(ep_e_learn))
        gm_error_history['learn'].append(np.mean(ep_gme_learn))

        # validation
        all_val_preds = []
        all_val_targets = []

        for x_val_batch, y_val_batch in zip(x_val, y_val): 
            y_hat_batch = pcrnn.forward_test(x_val_batch, T_infer, eta_infer) # for T-infer...we'll see what happens
            y_hat_batch = torch.stack(y_hat_batch)

            all_val_preds.append(y_hat_batch)
            all_val_targets.append(y_val_batch)

        all_val_preds = torch.cat(all_val_preds, dim=1) # along columns, so they each become their own column
        all_val_targets = torch.cat(all_val_targets, dim=1) # also along columns

        binary_preds = (all_val_preds.detach().flatten() >= 0.5).float()
        val_losses = torch.abs(all_val_targets - all_val_preds)
        avg_val_loss = torch.mean(val_losses).item() # not MSE, just absolute error so it can be compared with the baseline
        all_val_errors.append(avg_val_loss)

        binary_preds = (all_val_preds >= 0.5).float()
        accuracy = (binary_preds == all_val_targets).float().mean().item() # .float converts from bool to numerical value, which is then averaged with mean and the value is taken with .item
        all_accuracies.append(accuracy)

        if with_print and epoch % report_every == 0: print(f"Epoch {epoch+1}/{n_epochs}, VAL: val loss: {avg_val_loss:.5}, val accuracy: {accuracy:.5}; TRAIN: avg infer error: {np.mean(ep_e_infer):.5}, avg gme infer: {np.mean(ep_gme_infer):.5}, avg error learn: {np.mean(ep_e_learn):.5}, avg gme learn: {np.mean(ep_gme_learn):.5}")

    return error_history, gm_error_history, all_val_errors, all_accuracies

def train_pcrnn(pcrnn, n_epochs, T_infer, eta_infer, eta_learn, batch_size, with_print, random_seed=None, report_every=1): 
    all_trains, all_vals, all_tests = split_into_train_val_test((computer_decision_tensors, player_decision_tensors), random_seed=random_seed)

    all_trains = split_segments_to_tensor_pcrnn_format(all_trains)
    all_vals = split_segments_to_tensor_pcrnn_format(all_vals)
    all_tests = split_segments_to_tensor_pcrnn_format(all_tests)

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
    baseline_accuracy = get_majority_baseline_accuracy(train_targets, val_targets)

    test_targets = torch.cat([y.flatten() for y in test_y])
    baseline_test_loss = torch.mean(torch.abs(test_targets - train_mean))
    baseline_test_accuracy = get_majority_baseline_accuracy(train_targets, test_targets)

    out = train(pcrnn, n_epochs, train_x, train_y, val_x, val_y, eta_infer, eta_learn, T_infer, with_print, report_every=report_every)

    return out, float(baseline_loss.item()), baseline_accuracy, baseline_test_loss, baseline_test_accuracy, all_tests, train_x, train_y, val_x, val_y # so that I have both player and computer decisions; will be useful when testing

# so that model creation doesn't actually run unless I'm running this file
def main(): 
    print("\nModel Training Details")
    report_every = int(input("Report every X epochs (integers only): "))
    num_times_p = 0

    # gather all data first, so that the person running the code can just let it run after the beginning
    print("\nHyperparameters for player model: ")
    p_n_epochs = int(input("Number of epochs for training: "))
    p_T_infer = int(input("T infer (number of inference loops): "))
    p_eta_infer = float(input("Inference rate: "))
    p_eta_learn = float(input("Learning rate: "))

    print("\nTraining info: ")
    num_times_p = int(input("How many times would you like to train the player model? "))
    print()

    # train player model
    p_outs, p_mean_baselines, p_baseline_accs = [], [], []

    p_test = False
    if num_times_p == 1: 
        individual_test = input("Would you like to test the player model individually (y/n)? ")
        if individual_test == 'y': p_test = True

    for i in range(num_times_p): 
        print(f"\nStarting Player Model Training {i+1}/{num_times_p}")
        player_pcrnn = DPredictiveCodingRNN(29, pcn_dims, 1) # 17 bc 2 decisions and then 15 latents
        p_out, p_mean_baseline, p_baseline_acc, p_t_b_l, p_t_b_a, p_tests, p_train_x, p_train_y, p_val_x, p_val_y = train_pcrnn(player_pcrnn, p_n_epochs, p_T_infer, p_eta_infer, p_eta_learn, batch_size, with_print=True, report_every=report_every)
        p_outs.append(p_out)
        p_mean_baselines.append(p_mean_baseline)
        p_baseline_accs.append(p_baseline_acc)

        latent_results = run_all_latent_experiments(
            player_pcrnn,
            p_train_x,
            p_train_y,
            p_val_x,
            p_val_y,
            p_T_infer,
            p_eta_infer
        )

        for dim in player_pcrnn.pcn.dims[1:-1]:

            print(f"\n{dim}D validation reconstruction:")
            print(latent_results[f"reconstruction_{dim}d"])

            print(f"\n{dim}D validation classification:")
            print(latent_results[f"classification_{dim}d"])
        

    # average lowest loss and avg lowest accuracy, along w/ standard deviation for both
    p_final_losses = []
    p_final_accuracies = []
    for o in p_outs: 
        p_final_losses.append(o[2][-1])
        p_final_accuracies.append(o[3][-1])

    if p_test: 
        p_test_x, p_test_y = get_x_y_batches(p_tests, batch_size)
        all_y_preds = []
        all_y_targets = []

        with torch.no_grad(): 
            # needs to handle batching correctly 
            for x_test_batch, y_test_batch in zip(p_test_x, p_test_y): 
                preds = torch.stack(player_pcrnn.forward_test(x_test_batch, p_T_infer, p_eta_infer))
                all_y_preds.append(preds)
                all_y_targets.append(y_test_batch)
            
        all_y_preds = torch.cat(all_y_preds, dim=1) # columns smashed together
        all_y_targets = torch.cat(all_y_targets, dim=1)

        avg_test_loss = torch.mean(torch.abs(all_y_targets - all_y_preds)).item()
        
        binary_preds = (all_y_preds >= 0.5).float()
        test_accuracy = (binary_preds == all_y_targets).float().mean().item() # .float converts from bool to numerical value, which is then averaged with mean and the value is taken with .item

    print(f"\nResults of player PCRNN from {num_times_p} random training runs: ")
    print(f"Average final loss: {np.mean(p_final_losses)}, w/ standard deviation {np.std(p_final_losses, ddof=1)}") #TODO: confirm if ddof should be 1 here, I think bc these are only a few random samples from many different random samples there could have been that I should use it but I want to make sure
    print(f"vs average loss baseline: {np.mean(p_mean_baselines)}")
    print(f"Average final accuracy: {np.mean(p_final_accuracies)}, w/ standard deviation: {np.std(p_final_accuracies, ddof=1)}")
    print(f"Versus average baseline accuracy: {np.mean(p_baseline_accs)}")

    if p_test: 
        print(f"\nTest results from player PCRNN after {num_times_p} random training runs: ")
        print(f"Accuracy: {test_accuracy} vs baseline accuracy: {p_t_b_a}")
        print(f"Test loss: {avg_test_loss} vs baseline loss: {p_t_b_l}")
        print()

    # summarize results for player model and display
    p_inference_errors = [p_out[0]['infer'] for p_out in p_outs]
    p_inference_gm_errors = [p_out[1]['infer'] for p_out in p_outs]
    p_learning_errors = [p_out[0]['learn'] for p_out in p_outs]
    p_learning_gm_errors = [p_out[1]['learn'] for p_out in p_outs]

    p_val_errors = [p_out[2] for p_out in p_outs]
    p_val_accs = [p_out[3] for p_out in p_outs]

    display_pcrnn_results(p_n_epochs, p_inference_errors, p_inference_gm_errors, p_learning_errors, p_learning_gm_errors, p_val_errors, p_val_accs)

if __name__ == "__main__": 
    main()