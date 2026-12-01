import torch.nn as nn

from core.utils import ENCODING_SIZE

INPUT_SIZE = ENCODING_SIZE  # one-hot: 12 piece types x 64 squares
HIDDEN_SIZE = 2048
OUTPUT_SIZE = 1
LEARNING_RATE = 0.001


class TrainingDisabledOnModel(Exception):
    """Raised when train() is called on a model loaded for playing."""


class TrainingEnabledOnModel(Exception):
    """Raised when evaluate() is called on a model loaded for training."""


class UmkaNeuralNet(nn.Module):
    """A fully-connected network that scores a 64-square board encoding."""

    def __init__(self, input_size, hidden_size, output_size):
        super(UmkaNeuralNet, self).__init__()
        self.layer1 = nn.Linear(input_size, hidden_size)
        self.layer2 = nn.Linear(hidden_size, hidden_size)
        self.layer3 = nn.Linear(hidden_size, hidden_size)
        self.layer4 = nn.Linear(hidden_size, output_size)
        self.relu = nn.ReLU()

    def forward(self, x):
        output = self.layer1(x)
        output = self.relu(output)
        output = self.layer2(output)
        output = self.relu(output)
        output = self.layer3(output)
        output = self.relu(output)
        output = self.layer4(output)
        return output
