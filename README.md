# Predicting Prisoner's Dilemma Behavior with Machine Learning
## Instructions for running locally: 
Run the following commands in your terminal to set up a virtual environment using the provided requirements.txt.\
python -m venv .venv\
source .venv/bin/activate\
pip install -r requirements.txt\
\
And you're ready to go! 

## Repository map: 
### Datasets and Data Cleaning: 
- datasets folder: contains all csv datasets used for training all of the models
- datasets/data_pdf_faces_2017-03-19_16-36(2).csv: original data from Testori's psycopathy paper; data before processing (file origin: https://osf.io/d5czr/files/7hv6t, paper link: https://www.nature.com/articles/s41598-019-38796-0)
- datasets/datasets/data_with_computer_decisions.csv: cleaned version of the above, used for training the PCRNN and personality model
- datasets/Fields.csv: contains data for training the emotion neural network from https://zenodo.org/records/4321821
- data_cleaning.py: contains the code which created data_with_computer_decisions.csv from data_pdf_faces_2017-03-19_16-36(2).csv

### Personality model#: 
- train_personality_nn.py: code for data processing and hyperparameter tuning specific to the personality neural network
- training_functions.py: contains standard code for training a neural network, given certain inputs
- models.py: contains the architectural specifications for a basic neural network built with pytorch
- combining_models.py: finds the optimal percentage of the final prediction that should be due to the personality model versus the PCRNN model

### Emotion model: 
- train_emotion_nn.py: code for data processing and training specific to the emotion neural network
- training_functions.py: contains standard code for training a neural network, given certain inputs
- models.py: contains the architectural specifications for a basic neural network built with pytorch

### Predictive Coding RNN (strategy) model: 
- train_pcrnn.py: code for data processing and training specific to the PCRNN
- pcrnn.py: classes defining the functionality and architecture of a predictive coding RNN, using the predictive coding neural network from https://arxiv.org/html/2506.06332v1
- combining_models.py: finds the optimal percentage of the final prediction that should be due to the personality model versus the PCRNN model
**Note: class names for the pcrnn begin with a d to distinguish them from the old pcrnn class, which remains in this repository as a reference for a past architecture**

**Utility Files**: 
- visualization.py: contains functions for displaying training progression based on train function output
- rnn_diagnostic.py: contains ChatGPT-generated code for analyzing the predictive capabilities of each layer of a PCRNN; used for debugging internal representations
- train_test.py: contains generic neural network training functions that can be used for both the emotion neural network and the personality neural network
- baseline_functions.py: contains ChatGPT-generated code for calculating baseline losses and accuracies to compare model performance to

**Project evolution**: 
- RNN: I originally developed a simple RNN to model strategy and test if the data had patterns a model could learn at a base level
    - train_rnn.py: trains a basic neural network on the same data the PCRNN later trains on
    - models.py: contains the code for a basic pytorch RNN
    **WARNING**: This code has not been updated to align with the most recent versions of other files. Therefore, it may run incorrectly or not at all, since it references code that may no longer exist or perform its function differently. It is still included in this repository for archival purposes. 
