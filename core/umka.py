import datetime
import os
import shutil
import sys

import torch

from core.nn import UmkaNeuralNet, INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE, \
    LEARNING_RATE, TrainingDisabledOnModel, TrainingEnabledOnModel
from core.utils import board_tensor


class Umka:
    def __init__(self, path, training_enabled):
        """
        :param path: path to the checkpoint file, e.g. core/models/model.pth.tar
        :param training_enabled: True for training, False for playing.
        The checkpoint is loaded immediately if it exists.
        """
        self.path = path
        self.training_enabled = training_enabled
        self.model = UmkaNeuralNet(INPUT_SIZE, HIDDEN_SIZE, OUTPUT_SIZE)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(),
            lr=LEARNING_RATE,
            momentum=0.7,
            nesterov=True)
        self.__load_model()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.training_enabled:
            self.save_model()

    def get_model(self):
        return self.model

    def __load_model(self):
        if os.path.exists(self.path):
            if self.training_enabled:
                self.__backup_model()
            # stderr, so engine.py's protocol output on stdout stays clean
            print("=> loading checkpoint", self.path, file=sys.stderr)
            checkpoint = torch.load(self.path, map_location="cpu")
            inputs = checkpoint['state_dict']['layer1.weight'].shape[1]
            if inputs != INPUT_SIZE:
                raise RuntimeError(
                    "%s was trained with %d inputs per board, but the "
                    "current encoding has %d. Retrain it with "
                    "train_umka.py." % (self.path, inputs, INPUT_SIZE))
            self.model.load_state_dict(checkpoint['state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer'])
        elif not self.training_enabled:
            print("WARNING: no checkpoint at %s, playing with untrained "
                  "weights" % self.path, file=sys.stderr)

        if self.training_enabled:
            self.model.train()
        else:
            self.model.eval()

    def __backup_model(self):
        checkpoint_name = "%s_bk_%s" % (
            self.path, datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
        shutil.copy(self.path, checkpoint_name)

    def save_model(self):
        torch.save({
            'state_dict': self.model.state_dict(),
            'optimizer': self.optimizer.state_dict(),
        }, self.path)
        print("saving checkpoint:", self.path)

    def train(self, samples, labels):
        """
        :param samples: tensor of shape [n, INPUT_SIZE]
        :param labels: tensor of shape [m]; the shorter of the two is
        truncated so positions and scores stay aligned.
        """
        if not self.training_enabled:
            raise TrainingDisabledOnModel()

        n = min(len(samples), len(labels))
        if n == 0:
            return
        samples = torch.as_tensor(samples[:n], dtype=torch.float32)
        expected = torch.as_tensor(labels[:n], dtype=torch.float32)

        current = self.model(samples).view(-1)
        delta = torch.nn.functional.mse_loss(current, expected)
        self.optimizer.zero_grad()
        delta.backward()
        self.optimizer.step()
        print("%.6s,\t%.6s\tLoss: %.6s" % (
            current[0].item(), expected[0].item(), delta.item()))

    def evaluate(self, board):
        """Score a position from White's point of view."""
        if self.training_enabled:
            raise TrainingEnabledOnModel()
        sample = board_tensor(board=board)
        with torch.no_grad():
            evaluation = self.model(torch.FloatTensor(sample))
        # The network is trained on the full score, material included.
        return evaluation.item()
