import datetime
import os
import shutil
import sys

import torch

from core.nn import UmkaNeuralNet, LEARNING_RATE, TrainingDisabledOnModel, \
    TrainingEnabledOnModel
from core.utils import board_tensor, side_to_move_board


class Umka:
    def __init__(self, path, training_enabled):
        """
        :param path: path to the checkpoint file, e.g. core/models/model.pth.tar
        :param training_enabled: True for training, False for playing.
        The checkpoint is loaded immediately if it exists.
        """
        self.path = path
        self.training_enabled = training_enabled
        self.model = UmkaNeuralNet()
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
            expected = {k: tuple(v.shape)
                        for k, v in self.model.state_dict().items()}
            found = {k: tuple(v.shape)
                     for k, v in checkpoint['state_dict'].items()}
            if found != expected:
                raise RuntimeError(
                    "%s was trained for a different network or board "
                    "encoding than the current code. Retrain it with "
                    "train_umka.py." % self.path)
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
        # The network scores the board for the side to move, so Black-to-move
        # boards are flipped and their score negated back to White's view.
        sample = board_tensor(side_to_move_board(board))
        with torch.no_grad():
            evaluation = self.model(torch.FloatTensor(sample)).item()
        return evaluation if board.turn else -evaluation
