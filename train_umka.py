"""Train Umka's evaluation network on the annotated games in data/pgn.

The games are parsed once into memory and split by game into training and
validation sets. Every position is seen from the side to move. The network
is trained on win probability, sigmoid(centipawns / 400), so close
positions count more than lopsided ones. Training stops once validation
loss has not improved for --patience passes, and the checkpoint with the
lowest validation loss is saved to core/models/model.pth.tar in the format
core/umka.py loads.

    python train_umka.py                      # up to 20 passes, fresh weights
    python train_umka.py --resume             # continue the current model
    python train_umka.py --max-games 500      # quick smoke test
"""
import argparse
import datetime
import itertools
import os
import random
import shutil
import sys
import time

import torch

from core.nn import UmkaNeuralNet, INPUT_SIZE, LEARNING_RATE
from core.utils import annotated_sample_generator, lichess_eval_samples, \
    LABELS_PATH, LICHESS_EVALS_PATH
from settings import MODELS_DIR

MODEL_PATH = os.path.join(MODELS_DIR, "model.pth.tar")

# Labels and network output are centipawns / 1000. Win probability is
# sigmoid(centipawns / 400), i.e. sigmoid(2.5 * label).
WIN_PROB_SCALE = 1000 / 400

# For the centipawn error printed next to the training loss: clip mate-sized
# scores (up to about +-12) to 15 pawns, as earlier versions of this script
# did, so that number stays comparable with older runs.
LABEL_CLIP = 1.5


def win_prob(x):
    return torch.sigmoid(WIN_PROB_SCALE * x)


def log(*args):
    print(*args, flush=True)


# Positions are stored compactly as the one-hot indices of their pieces:
# at most 32 per board, padded with PAD. That is 64 bytes per position
# instead of 768 for the full one-hot vector, so ~14M positions fit in
# about 1 GB. Batches are expanded to one-hot on the training device.
MAX_PIECES = 32
PAD = INPUT_SIZE


def pack(positions):
    """Lists of one-hot indices (one list per position) as a
    [positions, MAX_PIECES] int16 tensor, padded with PAD."""
    lengths = torch.tensor([len(p) for p in positions])
    x = torch.full((len(positions), MAX_PIECES), PAD, dtype=torch.int16)
    rows = torch.repeat_interleave(torch.arange(len(positions)), lengths)
    starts = torch.repeat_interleave(torch.cumsum(lengths, 0) - lengths,
                                     lengths)
    cols = torch.arange(len(rows)) - starts
    x[rows, cols] = torch.tensor([i for p in positions for i in p],
                                 dtype=torch.int16)
    return x


def expand(packed, device):
    """A packed batch as float one-hot boards [batch, INPUT_SIZE]."""
    idx = packed.to(device).long()
    boards = torch.zeros(len(idx), INPUT_SIZE + 1, device=device)
    boards.scatter_(1, idx, 1.0)
    return boards[:, :INPUT_SIZE]  # drop the PAD column


def load_lichess(path, max_positions, chunk=200_000):
    """Packed positions and labels from a Lichess evaluations CSV."""
    start = time.time()
    xs, ys, positions, labels = [], [], [], []
    for count, (indices, label) in enumerate(
            itertools.islice(lichess_eval_samples(path), max_positions), 1):
        positions.append(indices)
        labels.append(label)
        if len(positions) == chunk:
            xs.append(pack(positions))
            ys.append(torch.tensor(labels, dtype=torch.float32))
            positions, labels = [], []
        if count % 1_000_000 == 0:
            log("  %d Lichess positions, %.0fs elapsed"
                % (count, time.time() - start))
    if positions:
        xs.append(pack(positions))
        ys.append(torch.tensor(labels, dtype=torch.float32))
    if not xs:
        return None
    return torch.cat(xs), torch.cat(ys)


def load_dataset(max_games, val_fraction, seed):
    """Parse the games once and split them by game, so positions from one
    game never land in both sets."""
    # Convert each game to compact tensors straight away: millions of
    # positions kept as Python lists would need many times the memory.
    games = []
    start = time.time()
    with open(LABELS_PATH) as f:
        total = sum(1 for _ in f)  # one labelled game per line
    if max_games:
        total = min(total, max_games)
    log("loading %d games from data/pgn..." % total)
    for count, (samples, labels) in enumerate(
            itertools.islice(annotated_sample_generator(), max_games), 1):
        if count % 2500 == 0 and count < total:
            elapsed = time.time() - start
            log("  %d/%d games (%d%%), %.0fs elapsed, ~%.0fs left"
                % (count, total, 100 * count / total, elapsed,
                   elapsed / count * (total - count)))
        n = min(len(samples), len(labels))
        if n:
            games.append((pack(samples[:n]),
                          torch.tensor(labels[:n], dtype=torch.float32)))
    random.Random(seed).shuffle(games)
    n_val = max(1, int(len(games) * val_fraction))

    def to_tensors(subset):
        x = torch.cat([s for s, _ in subset])
        y = torch.cat([l for _, l in subset])
        return x, y

    return len(games), to_tensors(games[n_val:]), to_tensors(games[:n_val])


def evaluate_loss(model, x, y, device, batch_size=4096):
    """Return (win-probability MSE, clipped centipawn MSE) over x, y."""
    model.eval()
    wp_total = cp_total = 0.0
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            xb = expand(x[i:i + batch_size], device)
            yb = y[i:i + batch_size].to(device)
            out = model(xb).view(-1)
            wp_total += torch.nn.functional.mse_loss(
                win_prob(out), win_prob(yb), reduction="sum").item()
            cp_total += torch.nn.functional.mse_loss(
                out.clamp(-LABEL_CLIP, LABEL_CLIP),
                yb.clamp(-LABEL_CLIP, LABEL_CLIP), reduction="sum").item()
    model.train()
    return wp_total / len(x), cp_total / len(x)


def save_checkpoint(model, path):
    """Save in the format Umka loads: weights plus an SGD optimizer state
    built with the same settings as core/umka.py."""
    model = model.to("cpu")
    sgd = torch.optim.SGD(model.parameters(), lr=LEARNING_RATE,
                          momentum=0.7, nesterov=True)
    tmp = path + ".tmp"
    torch.save({"state_dict": model.state_dict(),
                "optimizer": sgd.state_dict()}, tmp)
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--epochs", type=int, default=20,
                        help="maximum passes; early stopping usually ends "
                             "training sooner")
    parser.add_argument("--patience", type=int, default=2,
                        help="stop after this many passes without a better "
                             "validation loss")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01,
                        help="AdamW weight decay, against overfitting")
    parser.add_argument("--val-fraction", type=float, default=0.05)
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--lichess", default=LICHESS_EVALS_PATH,
                        help="extra training positions from "
                             "data/fetch_lichess_evals.py; used when the "
                             "file exists")
    parser.add_argument("--lichess-positions", type=int, default=None,
                        help="use only the first N Lichess positions")
    parser.add_argument("--no-lichess", action="store_true",
                        help="train on the annotated games only")
    parser.add_argument("--resume", action="store_true",
                        help="start from the current model instead of "
                             "fresh weights")
    parser.add_argument("--out", default=MODEL_PATH)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        device = "cuda"
    elif torch.backends.mps.is_available():
        device = "mps"
    else:
        device = "cpu"

    start = time.time()
    n_games, (x_train, y_train), (x_val, y_val) = load_dataset(
        args.max_games, args.val_fraction, args.seed)
    log("loaded %d games in %.0fs: %d training positions, %d validation"
        % (n_games, time.time() - start, len(x_train), len(x_val)))
    # Lichess positions only add training data. Validation stays on held-out
    # annotated games, so the numbers remain comparable with earlier runs.
    if not args.no_lichess and os.path.exists(args.lichess):
        log("loading Lichess positions from", args.lichess)
        lichess = load_lichess(args.lichess, args.lichess_positions)
        if lichess:
            x_train = torch.cat([x_train, lichess[0]])
            y_train = torch.cat([y_train, lichess[1]])
            log("added %d Lichess positions: %d training positions in total"
                % (len(lichess[0]), len(x_train)))
    zero = torch.zeros_like(y_val)
    log("baseline (always predict 0): val %.5f, cp %.5f"
        % (torch.nn.functional.mse_loss(win_prob(zero), win_prob(y_val)),
           torch.nn.functional.mse_loss(
               zero, y_val.clamp(-LABEL_CLIP, LABEL_CLIP))))
    log("val = win-probability error (trained on); cp = centipawn error "
        "(comparable with older runs)")

    model = UmkaNeuralNet()
    if args.resume and os.path.exists(args.out):
        checkpoint = torch.load(args.out, map_location="cpu")
        try:
            model.load_state_dict(checkpoint["state_dict"])
        except RuntimeError:
            sys.exit("%s is for a different network or board encoding; "
                     "train from fresh weights (without --resume)."
                     % args.out)
        log("resuming from", args.out)

    # Keep exactly one backup of the model being replaced.
    if os.path.exists(args.out):
        backup = "%s_bk_%s" % (
            args.out, datetime.datetime.now().strftime("%Y-%m-%d-%H-%M-%S"))
        shutil.copy(args.out, backup)
        log("backed up previous model to", backup)

    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr,
                                  weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs)
    loss_fn = torch.nn.MSELoss()

    best_val, cp = evaluate_loss(model, x_val, y_val, device)
    log("epoch 0: val %.5f  cp %.5f  (device %s)" % (best_val, cp, device))
    if not args.resume:
        best_val = float("inf")  # always replace with a trained model
    best_epoch = 0

    for epoch in range(1, args.epochs + 1):
        epoch_start = time.time()
        order = torch.randperm(len(x_train))
        running = 0.0
        for i in range(0, len(order), args.batch_size):
            idx = order[i:i + args.batch_size]
            xb = expand(x_train[idx], device)
            yb = y_train[idx].to(device)
            loss = loss_fn(win_prob(model(xb).view(-1)), win_prob(yb))
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            running += loss.item() * len(idx)
        scheduler.step()

        train_loss = running / len(x_train)
        val_loss, cp = evaluate_loss(model, x_val, y_val, device)
        note = ""
        if val_loss < best_val:
            best_val, best_epoch = val_loss, epoch
            save_checkpoint(model, args.out)
            model.to(device)
            note = "  saved"
        log("epoch %d/%d: train %.5f  val %.5f  cp %.5f  (%.0fs)%s"
            % (epoch, args.epochs, train_loss, val_loss, cp,
               time.time() - epoch_start, note))
        if epoch - best_epoch >= args.patience:
            log("no improvement for %d passes, stopping early"
                % args.patience)
            break

    log("done in %.0f min, best val %.5f (pass %d) -> %s"
        % ((time.time() - start) / 60, best_val, best_epoch, args.out))


if __name__ == "__main__":
    sys.exit(main())
