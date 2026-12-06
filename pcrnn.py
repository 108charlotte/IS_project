# I created this file to work on everything from scratch with the PCRNN, rather than using my existing files, in order to stay focused on what's happening and keep everything in the same place. Because of this, functionality may later be migrated out of this file and into the file it was originally intended to be in. 
# https://github.com/Monadillo/pcn-intro/blob/main/pcn_cifar10_notebook.ipynb
# NOTE: my code is flipped (bottom layer is actually the 'top' layer theoretically, and vice versa). This was easier to implement because of the code I had previously, and it makes no practical difference because I just made inference and learning flow in the opposite directions from usual. However, it is important to note in order to understand this code. 

import torch
import torch.nn as nn
import numpy as np
import copy

# TODO: add energy

# discriminative version

# layers
class DPCNLayer(nn.Module): # represents a single layer of a PCN. able to store weights and perform a forward step during inference
    def __init__(self, in_dim, out_dim, activation_fn=torch.tanh, activation_deriv=lambda a: 1 - torch.tanh(a).pow(2)): # I may turn this into tanh
        super().__init__()
        self.W = nn.Parameter(torch.empty(out_dim, in_dim)) # layer weights
        nn.init.xavier_uniform_(self.W) # initialize W_ls with xavier init
        self.activation_fn = activation_fn
        self.activation_deriv = activation_deriv

    def forward(self, x_below): 
        a = x_below @ self.W.T # matrix multiplication
        x_hat = self.activation_fn(a)
        # print(f"{type(x_hat)=}")
        return x_hat, a

    
# boxes (PCN)
class DPredictiveCodingNetwork(nn.Module): # represents a full PCN which combines PCN layers and can perform both inference and learning
    def __init__(self, dims, activation_fn=torch.tanh, activation_deriv=lambda a: 1 - torch.tanh(a).pow(2), eta_readout_learn=0.001): 
        super().__init__()
        self.dims = dims # number of layers it will have
        self.L = len(dims)-1
        self.layers = nn.ModuleList()
        # creating layer list
        for l in range(self.L): 
            if l == self.L - 1: # top layer (prediction, needs sigmoid)
                self.layers.append(DPCNLayer(dims[l], dims[l+1], activation_fn=torch.sigmoid, activation_deriv=lambda a: torch.sigmoid(a) * (1-torch.sigmoid(a))))
            else: 
                self.layers.append(DPCNLayer(dims[l], dims[l+1], activation_fn=activation_fn, activation_deriv=activation_deriv))

    def init_latents(self, batch_size): # initializes latents to random numbers drawn from a normal distribution
        return [
            torch.randn(batch_size, d, requires_grad=False)
            for d in self.dims[1:-1] # don't include the output, bc its clamped, or the input, bc its not really part of the network (its clamped too)
        ]
    
    # this doesn't have enough functionality to really need to be its own function, but it is anyways in case I need to add more functionality later
    def predict_latents(self, layer, layer_inputs_latents): # l+1 inputs latents
        x_hat, a = layer(layer_inputs_latents)
        return x_hat, a

    def compute_errors(self, inputs_latents): 
        errors, gain_modulated_errors, all_activations = [], [], [] # gain modulated errors are errors scaled by activations, so there's a nonlinearity in the error I think? 

        for l, layer in enumerate(self.layers): 
            x_hat, a = self.predict_latents(layer, inputs_latents[l]) # predicts latents for the layer up
            all_activations.append(a)
            actual_latent = inputs_latents[l+1]
            err = actual_latent - x_hat # error = actual latent minus predicted latent (eps latent)
            gm_err = err*layer.activation_deriv(a) # gain modulated error, the error scaled by the derivative; this is what's used for gradient descent
            
            # for logging purposes, to see how the model is learning
            errors.append(err)
            gain_modulated_errors.append(gm_err)
        
        return errors, gain_modulated_errors, all_activations

    def calculate_error(self, layer, layer_latents, pred_layer_latents): 
        x_hat, a = self.predict_latents(layer, layer_latents)
        err = pred_layer_latents - x_hat
        gm_err = err*layer.activation_deriv(a)
        return err, gm_err, a

    def calculate_latent_grad(self, error_latent, gain_mod_error_last_latent, weights_last_latent): 
        # error at the layer - the weight at the last layer times the weighted error at the last layer
        grad_xl = error_latent - gain_mod_error_last_latent @ weights_last_latent
        return grad_xl
    
    def infer(self, latents, eta_infer, clamp_output=False): # output clamped during training, not during testing; no y_batch used during testing, but used during training to inform latent updates for layer 2
        working_latents = [latent.clone() for latent in latents] # this is so that I don't accidentally update the original latent_states list otherwise; used https://stackoverflow.com/questions/17873384/how-to-deep-copy-a-list
        
        # loop through every layer
        for l in range(1, self.L + 1): 
            # 1. calculate errors between that layer, the layer above it, and the layer below it
            err_below, gm_err_below, a_below = self.calculate_error(self.layers[l-1], working_latents[l-1], working_latents[l])
            
            # 2. calculate gradients to minimize those errors
            if l == self.L: # top layer, no normal error above but gets special supervised error
                grad_xl = err_below
            else: # use both error above and error below it
                # these errors (predicting what's above) don't exist for the top layer, so they have to be calculated here
                err, gm_err, a = self.calculate_error(self.layers[l], working_latents[l], working_latents[l+1]) # TODO: make sure this is going in the right direction
                grad_xl = self.calculate_latent_grad(err_below, gm_err, self.layers[l].W)
            
            # 3. apply that gradient to the latents
            if not (l == self.L and clamp_output): 
                working_latents[l] -= (eta_infer * grad_xl)
        
        errors, gain_modulated_errors, all_activations = self.compute_errors(working_latents) # calculated with updated values
        return working_latents, errors, gain_modulated_errors, all_activations
    
    def inference(self, T_infer, x_batch, eta_infer, y_batch=None, clamp_output=False): 
        inputs_latents = [x_batch] + self.init_latents(x_batch.shape[0])
        if y_batch is not None: 
            if y_batch.ndim == 1: # only has 1 dimension
                y_batch = [y_batch.float().unsqueeze(1)] # needs to have a column of 1
            inputs_latents.append(y_batch)
        else: # testing
            inputs_latents += [torch.full((x_batch.shape[0], 1), 0.5)] # 1 column, number of rows as a batch, fill w/ 0.5 bc its halfway btw the 2 decisions
        
        # to catch a few bugs: 
        if clamp_output and y_batch is None: 
            raise ValueError("ERROR: y_batch is required when clamp_output=True") # a print statement will get lost
        all_errors, all_gm_errors, all_activations = [], [], []

        for t in range(1, T_infer + 1): 
            inputs_latents, errors, gain_modulated_errors, activations = self.infer(inputs_latents, eta_infer, clamp_output=clamp_output)
            all_errors.append(errors)
            all_gm_errors.append(gain_modulated_errors)
            all_activations.append(activations) # creates a nested list

        return inputs_latents, all_errors, all_gm_errors, all_activations

    # NOTE: this has been updated to include a supervised weight gradient in addition to other gradients, so that the model is encouraged to retain useful information about the prediction
    def learn(self, x_batch, y_batch, inputs_latents, eta_learn): 
        # all of the below stay constant throughout bc the latents aren't changing; calculate them once, then use them in the loop
        errors, gm_errors, activations = self.compute_errors(inputs_latents)
        
        # weight updates based on latent state errors
        with torch.no_grad(): 
            for l in range(self.L): 
                # below code from code sample provided in pcn paper (https://arxiv.org/html/2506.06332v1)
                # TODO: figure out why they're dividing by batch length
                # detached bc its a manual update
                pc_grad = -(gm_errors[l].T @ inputs_latents[l].detach()) / len(x_batch)  # -gm_errors represents the hadamard product of the error at each layer with the derivative of the activation function applied to the activation

                self.layers[l].W -= eta_learn * pc_grad

        return inputs_latents, errors, gm_errors


class DPredictiveCodingRNN(nn.Module): 
    def __init__(self, nn_dims, activation_fn=torch.tanh, activation_deriv=lambda a: 1 - torch.tanh(a).pow(2), eta_readout_learn=0.001): # nn_dims will be 2 for me, plus 1 output layer
        super().__init__()
        self.nn_dims = nn_dims
        self.pcn = DPredictiveCodingNetwork(nn_dims, activation_fn, activation_deriv, eta_readout_learn)
    
    def average_error(self, all_errors): 
        # all_errors is a list of tensors - this code is generated by ChatGPT to calculate the average error
        return np.mean([
            error.abs().mean().item() # only positive so neg and pos errors don't cancel out
            for iteration in all_errors
            for error in iteration
        ])
    
    def forward_train(self, x_batch, y_batch, T_infer, eta_infer, eta_learn): # eta_infer is learning rate
        '''
        Goes through each PCN in the RNN and trains it to predict its elements of y_batch given its elements of x_batch
        '''
        # x_batch is a sequence of pd decisions
        # go through each PCN and train it separately, with the others frozen
        # TODO: think about batching/what I'm doing on a technical level
        batch_size = x_batch[0].shape[0]
        last_activations = self.pcn.init_latents(batch_size) # init latents already excludes output latent
        errors_latents, gm_errors_latents, errors_learn, gm_errors_learn = [], [], [], []

        for i in range(len(x_batch)): 
            this_pcn_x = x_batch[i] # NOTE: x_batch needs to have the format: d1 is step, d2 is sequence of timesteps, d3 is player decision + computer decision
            this_pcn_y = y_batch[i] # same note applies here
            this_pcn_x = torch.cat([x_batch[i]] + last_activations, dim=1) # [torch.zeros(x_batch[i].shape[0], dim, device=x_batch[i].device, dtype=x_batch[i].dtype) for dim in self.pcn.dims[1:-1]], dim=1)# torch.cat([this_pcn_x] + last_activations, dim=1)
            inputs_latents, all_errors_infer, all_gm_errs_infer, _ = self.pcn.inference(T_infer, this_pcn_x, eta_infer, y_batch=this_pcn_y, clamp_output=True)
            errors, gm_errors, activations = self.pcn.compute_errors(inputs_latents)
            inputs_latents, all_errors_learn, all_gm_errors_learn = self.pcn.learn(this_pcn_x, this_pcn_y, inputs_latents, eta_learn)
            last_activations = [latent.detach() for latent in inputs_latents[1:-1]]

            # storing average errors for each pcn
            errors_latents.append(self.average_error([errors]))
            gm_errors_latents.append(self.average_error([gm_errors]))
            errors_learn.append(self.average_error([all_errors_learn]))
            if all_gm_errors_learn:
                gm_errors_learn.append(self.average_error(all_gm_errors_learn))
            else:
                gm_errors_learn.append(0.0)

        avg_errors_latents = np.mean(errors_latents)
        avg_gme_latents = np.mean(gm_errors_latents)
        avg_errors_learn = np.mean(errors_learn)
        avg_gme_learn = np.mean(gm_errors_learn)

        # only returning average errors across all inferences and the single learning pass that's done
        return avg_errors_latents, avg_gme_latents, avg_errors_learn, avg_gme_learn

    def forward_test(self, x_batch, T_infer, eta_infer): 
        all_y_preds = []
        batch_size = x_batch[0].shape[0] # requires a very specific formatting of x_batch
        last_activations = self.pcn.init_latents(batch_size) # already doesn't include label latent
        for i in range(len(x_batch)): # using sequence length 
            this_pcn_x = x_batch[i] # needs to have the same format as x_batch in forward_train
            # note: dims purposefully don't include top dim (prediction)
            this_pcn_x = torch.cat([x_batch[i]] + last_activations, dim=1) # [torch.zeros(x_batch[i].shape[0], dim, device=x_batch[i].device, dtype=x_batch[i].dtype) for dim in self.pcn.dims[1:-1]], dim=1)# torch.cat([this_pcn_x] + last_activations, dim=1)
            inputs_latents, all_errors_latents, all_gm_errors_latents, activations = self.pcn.inference(T_infer, this_pcn_x, eta_infer, clamp_output=False)
            last_activations = [latent.detach() for latent in inputs_latents[1:-1]]
            last_latent = inputs_latents[-1]
            all_y_preds.append(last_latent)
        return all_y_preds


# old code: includes additional supervised learning and inference signal rather than integrating prediction directly into the architecture

# layers
class PCNLayer(nn.Module): # represents a single layer of a PCN. able to store weights and perform a forward step during inference
    def __init__(self, in_dim, out_dim, activation_fn=torch.tanh, activation_deriv=lambda a: 1 - torch.tanh(a).pow(2)): # I may turn this into tanh
        super().__init__()
        self.W = nn.Parameter(torch.empty(out_dim, in_dim)) # layer weights
        nn.init.xavier_uniform_(self.W) # initialize W_ls with xavier init
        self.activation_fn = activation_fn
        self.activation_deriv = activation_deriv

    def forward(self, x_below): 
        a = x_below @ self.W.T # matrix multiplication
        x_hat = self.activation_fn(a)
        return x_hat, a

    
# boxes (PCN)
class PredictiveCodingNetwork(nn.Module): # represents a full PCN which combines PCN layers and can perform both inference and learning
    def __init__(self, dims, output_dim, activation_fn=torch.tanh, activation_deriv=lambda a: 1 - torch.tanh(a).pow(2), eta_readout_learn=0.001): 
        super().__init__()
        self.dims = dims # number of layers it will have
        self.L = len(dims)-1
        # inputs_latents[1] = first layer, inputs_latents[2] = second layer, etc. 
        self.layers = nn.ModuleList([ # predicts from the bottom (the input) to the top - this is just because its simpler to do for how I had my network configured before, there's no actual significance abt what's the "bottom" and what's the "top"
            PCNLayer(in_dim=dims[l], out_dim=dims[l+1], activation_fn=activation_fn, activation_deriv=activation_deriv)
            for l in range(self.L)
        ])
        self.readout = nn.Linear(dims[-1], output_dim)
        # so that I don't have to deal with the readout manually
        self.readout_optimizer = torch.optim.Adam(self.readout.parameters(), lr=eta_readout_learn)
        self.readout_loss = nn.BCEWithLogitsLoss() # bc its a classification task
        self.readout_activation = nn.Sigmoid()

    def init_latents(self, batch_size): # initializes latents to random numbers drawn from a normal distribution
        return [
            torch.randn(batch_size, d, requires_grad=False)
            for d in self.dims[1:]
        ]
    
    # this doesn't have enough functionality to really need to be its own function, but it is anyways in case I need to add more functionality later
    def predict_latents(self, layer, layer_inputs_latents): # l+1 inputs latents
        x_hat, a = layer(layer_inputs_latents)
        return x_hat, a

    def compute_errors(self, inputs_latents): 
        errors, gain_modulated_errors, all_activations = [], [], [] # gain modulated errors are errors scaled by activations, so there's a nonlinearity in the error I think? 

        for l, layer in enumerate(self.layers): 
            x_hat, a = self.predict_latents(layer, inputs_latents[l]) # predicts latents for the layer up
            all_activations.append(a)
            actual_latent = inputs_latents[l+1]
            err = actual_latent - x_hat # error = actual latent minus predicted latent (eps latent)
            gm_err = err*layer.activation_deriv(a) # gain modulated error, the error scaled by the derivative; this is what's used for gradient descent
            
            # for logging purposes, to see how the model is learning
            errors.append(err)
            gain_modulated_errors.append(gm_err)
        
        return errors, gain_modulated_errors, all_activations

    def calculate_error(self, layer, layer_latents, pred_layer_latents): 
        x_hat, a = self.predict_latents(layer, layer_latents)
        err = pred_layer_latents - x_hat
        gm_err = err*layer.activation_deriv(a)
        return err, gm_err, a

    def calculate_latent_grad(self, error_latent, gain_mod_error_last_latent, weights_last_latent): 
        # error at the layer - the weight at the last layer times the weighted error at the last layer
        grad_xl = error_latent - gain_mod_error_last_latent @ weights_last_latent
        return grad_xl
    
    def infer(self, latents, eta_infer, y_batch=None, sup_grad_weight=1): # no y_batch used during testing, but used during training to inform latent updates for layer 2
        working_latents = [latent.clone() for latent in latents] # this is so that I don't accidentally update the original latent_states list otherwise
        
        # loop through every layer
        for l in range(1, self.L + 1): 
            # 1. calculate errors between that layer, the layer above it, and the layer below it
            err_below, gm_err_below, a_below = self.calculate_error(self.layers[l-1], working_latents[l-1], working_latents[l])
            
            # 2. calculate gradients to minimize those errors
            if l == self.L: # top layer, no normal error above but gets special supervised error
                grad_xl = err_below
                
                # supervised (training only) - the top layer (layer 2, in my case), includes error calculated from the actual label
                if y_batch is not None: 
                    logits = self.readout(working_latents[self.L])
                    targets = y_batch.float().reshape_as(logits)
                    sup_grad = ((torch.sigmoid(logits)-targets) @ self.readout.weight) / y_batch.shape[0] # dividing by batch size bc using BCEwithlogitsloss #TODO: check this formula
                    grad_xl += sup_grad * sup_grad_weight
            else: # use both error above and error below it
                # these errors (predicting what's above) don't exist for the top layer, so they have to be calculated here
                err, gm_err, a = self.calculate_error(self.layers[l], working_latents[l], working_latents[l+1]) # TODO: make sure this is going in the right direction
                grad_xl = self.calculate_latent_grad(err_below, gm_err, self.layers[l].W)
            
            # 3. apply that gradient to the latents
            working_latents[l] =  working_latents[l] - (eta_infer * grad_xl)
        
        errors, gain_modulated_errors, all_activations = self.compute_errors(working_latents) # calculated with updated values
        return working_latents, errors, gain_modulated_errors, all_activations
    
    def inference(self, T_infer, x_batch, eta_infer, y_batch=None): 
        inputs_latents = [x_batch] + self.init_latents(x_batch.shape[0])
        all_errors, all_gm_errors, all_activations = [], [], []

        for t in range(1, T_infer + 1): 
            inputs_latents, errors, gain_modulated_errors, activations = self.infer(inputs_latents, eta_infer, y_batch=y_batch)
            all_errors.append(errors)
            all_gm_errors.append(gain_modulated_errors)
            all_activations.append(activations) # creates a nested list

        return inputs_latents, all_errors, all_gm_errors, all_activations

    # NOTE: this has been updated to include a supervised weight gradient in addition to other gradients, so that the model is encouraged to retain useful information about the prediction
    def learn(self, x_batch, y_batch, inputs_latents, eta_learn, pc_weight=1, sup_weight=250): 
        all_errors, all_gm_errors = [], []
        # all of the below stay constant throughout bc the latents aren't changing; calculate them once, then use them in the loop
        errors, gm_errors, activations = self.compute_errors(inputs_latents)

        # 1. calculate supervised loss
        top_latent = inputs_latents[self.L]
        logits = self.readout(top_latent)
        targets = y_batch.float().reshape_as(logits)
        loss = self.readout_loss(logits, targets)

        # 2. calculate supevised gradient using loss
        weights = [layer.W for layer in self.layers]
        sup_grads = torch.autograd.grad(loss, weights, retain_graph=True, allow_unused=True) # retrain graph bc I need the loss again for readout, and allow_unused makes it not break when some are None

        # NOTE: confirmed that supervised gradients are reaching layers, but they have a much, much larger influence on layer 1 (the upper layer) than layer 0 (the lower layer)
        # 3. update readout based on loss
        self.readout_optimizer.zero_grad()
        loss.backward()
        self.readout_optimizer.step()
            
        # 4. weight updates based on latent state errors
        with torch.no_grad(): 
            for l in range(self.L): 
                # below code from code sample provided in pcn paper (https://arxiv.org/html/2506.06332v1)
                # TODO: figure out why they're dividing by batch length
                # detached bc its a manual update
                pc_grad = -(gm_errors[l].T @ inputs_latents[l].detach()) / len(x_batch)  # -gm_errors represents the hadamard product of the error at each layer with the derivative of the activation function applied to the activation
                if sup_grads[l] is not None: 
                    sup_grad = sup_grads[l]
                else: 
                    sup_grad = torch.zeros_like(pc_grad)

                grad_wl = (pc_weight * pc_grad + sup_grad * sup_weight)
                self.layers[l].W -= eta_learn * grad_wl


                print(f"\nLayer {l}")
                print(f"PC gradient norm: {pc_grad.norm().item():.8f}")
                print(f"Supervised gradient norm: {sup_grad.norm().item():.8f}")
                print(
                    f"Weighted supervised gradient norm: "
                    f"{(sup_grad*sup_weight).norm().item():.8f}"
                )

                cosine = torch.nn.functional.cosine_similarity(
                    pc_grad.flatten(),
                    (sup_grad*sup_weight).flatten(),
                    dim=0
                )

                print(f"Layer {l} gradient cosine similarity: {cosine.item():.6f}")

                self.layers[l].W -= eta_learn * grad_wl

                print(f"PC gradient norm: {sup_grad.norm().item():.8f}")

                if sup_grads[l] is not None:
                    print(
                        f"Supervised gradient norm: "
                        f"{sup_grads[l].norm().item():.8f}"
                    )
                    print(
                        f"Weighted supervised gradient norm: "
                        f"{(sup_grads[l] * sup_weight).norm().item():.8f}"
                    )

                cosine = torch.nn.functional.cosine_similarity(
                    pc_grad.flatten(),
                    sup_grad.flatten(),
                    dim=0
                )
        
        # y_hat = self.readout_activation(self.readout(top_latent_state))

        all_errors.append(loss)
        return inputs_latents, all_errors, all_gm_errors


class PredictiveCodingRNN(nn.Module): 
    def __init__(self, nn_dims, nn_output_dim, activation_fn=torch.tanh, activation_deriv=lambda a: 1 - torch.tanh(a).pow(2), eta_readout_learn=0.001): # nn_dims will be 2 for me, plus 1 output layer
        super().__init__()
        self.nn_dims = nn_dims
        self.pcn = PredictiveCodingNetwork(nn_dims, nn_output_dim, activation_fn, activation_deriv, eta_readout_learn)
    
    def _calculate_energies(self, errors, eps_sup, batch_size): 
        supervised_energy = 0.5 * eps_sup.pow(2).sum().item() / batch_size
        latent_energy = 0.5 * sum(e.pow(2).sum().item() for e in errors) / batch_size
        return supervised_energy, latent_energy
    
    def average_error(self, all_errors): 
        # all_errors is a list of tensors - this code is generated by ChatGPT to calculate the average error
        return np.mean([
            error.abs().mean().item() # only positive so neg and pos errors don't cancel out
            for iteration in all_errors
            for error in iteration
        ])
    
    def forward_train(self, x_batch, y_batch, T_infer, eta_infer, eta_learn): # eta_infer is learning rate
        '''
        Goes through each PCN in the RNN and trains it to predict its elements of y_batch given its elements of x_batch
        '''
        # x_batch is a sequence of pd decisions
        # go through each PCN and train it separately, with the others frozen
        # TODO: think about batching/what I'm doing on a technical level
        batch_size = x_batch[0].shape[0]
        last_activations = self.pcn.init_latents(batch_size)[:-1]
        errors_latents, gm_errors_latents, errors_learn, gm_errors_learn = [], [], [], []

        for i in range(len(x_batch)): 
            this_pcn_x = x_batch[i] # NOTE: x_batch needs to have the format: d1 is step, d2 is sequence of timesteps, d3 is player decision + computer decision
            this_pcn_y = y_batch[i] # same note applies here
            this_pcn_x = torch.cat([x_batch[i]] + last_activations, dim=1) # [torch.zeros(x_batch[i].shape[0], dim, device=x_batch[i].device, dtype=x_batch[i].dtype) for dim in self.pcn.dims[1:-1]], dim=1)# torch.cat([this_pcn_x] + last_activations, dim=1)
            inputs_latents, all_errors_infer, all_gm_errs_infer, _ = self.pcn.inference(T_infer, this_pcn_x, eta_infer, y_batch=None)
            errors, gm_errors, activations = self.pcn.compute_errors(inputs_latents)
            inputs_latents, all_errors_learn, all_gm_errors_learn = self.pcn.learn(this_pcn_x, this_pcn_y, inputs_latents, eta_learn, pc_weight=1, sup_weight=250)
            last_activations = [latent.detach() for latent in inputs_latents[1:-1]]

            # storing average errors for each pcn
            errors_latents.append(self.average_error([errors]))
            gm_errors_latents.append(self.average_error([gm_errors]))
            errors_learn.append(all_errors_learn[0].item())
            if all_gm_errors_learn:
                gm_errors_learn.append(self.average_error(all_gm_errors_learn))
            else:
                gm_errors_learn.append(0.0)

        avg_errors_latents = np.mean(errors_latents)
        avg_gme_latents = np.mean(gm_errors_latents)
        avg_errors_learn = np.mean(errors_learn)
        avg_gme_learn = np.mean(gm_errors_learn)

        # only returning average errors across all inferences and the single learning pass that's done
        return avg_errors_latents, avg_gme_latents, avg_errors_learn, avg_gme_learn

    def forward_test(self, x_batch, T_infer, eta_infer): 
        all_y_preds = []
        batch_size = x_batch[0].shape[0] # requires a very specific formatting of x_batch
        last_activations = self.pcn.init_latents(batch_size)[:-1]
        for i in range(len(x_batch)): # using sequence length 
            this_pcn_x = x_batch[i] # needs to have the same format as x_batch in forward_train
            # note: dims purposefully don't include top dim (prediction)
            this_pcn_x = torch.cat([x_batch[i]] + last_activations, dim=1) # [torch.zeros(x_batch[i].shape[0], dim, device=x_batch[i].device, dtype=x_batch[i].dtype) for dim in self.pcn.dims[1:-1]], dim=1)# torch.cat([this_pcn_x] + last_activations, dim=1)
            inputs_latents, all_errors_latents, all_gm_errors_latents, activations = self.pcn.inference(T_infer, this_pcn_x, eta_infer)
            last_activations = [latent.detach() for latent in inputs_latents[1:-1]]
            last_latent = inputs_latents[len(inputs_latents)-1]
            y_pred = self.pcn.readout(last_latent)
            y_pred = self.pcn.readout_activation(y_pred)
            all_y_preds.append(y_pred)
        return all_y_preds