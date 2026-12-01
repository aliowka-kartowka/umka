import torch.nn as nn

from core.utils import ENCODING_SIZE

INPUT_SIZE = ENCODING_SIZE  # one-hot: 12 piece types x 64 squares
HIDDEN_SIZES = (512, 256)
OUTPUT_SIZE = 1
DROPOUT = 0.2  # only active while training; model.eval() turns it off
LEARNING_RATE = 0.001


class TrainingDisabledOnModel(Exception):
    """Raised when train() is called on a model loaded for playing."""


class TrainingEnabledOnModel(Exception):
    """Raised when evaluate() is called on a model loaded for training."""


class UmkaNeuralNet(nn.Module):
    """A fully-connected network that scores a one-hot board for the side
    to move, in centipawns / 1000."""

    def __init__(self, input_size=INPUT_SIZE, hidden_sizes=HIDDEN_SIZES,
                 output_size=OUTPUT_SIZE, dropout=DROPOUT):
        super(UmkaNeuralNet, self).__init__()
        first, second = hidden_sizes
        self.layer1 = nn.Linear(input_size, first)
        self.layer2 = nn.Linear(first, second)
        self.layer3 = nn.Linear(second, output_size)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        output = self.dropout(self.relu(self.layer1(x)))
        output = self.dropout(self.relu(self.layer2(output)))
        return self.layer3(output)
