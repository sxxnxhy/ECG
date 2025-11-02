
# Data paths 
TRAIN_CSV = '../../code/ECG/data/mitbih_train.csv'
TEST_CSV = '../../code/ECG/data/mitbih_test.csv'

# Training hyperparameters
BATCH_SIZE = 516
EPOCHS = 10
LR = 1e-3

# Other
SAVE_DIR = 'models/revised'
USE_CPU = False

# Reproducibility seed (simple global RNG seeding)
SEED = 42

# Additional runtime flags used by training scripts
# If True, training will compute class weights and pass them to CrossEntropyLoss
USE_CLASS_WEIGHT = False
# If True, training will use a WeightedRandomSampler to balance mini-batches
USE_SAMPLER = False

