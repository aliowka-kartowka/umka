import csv
import os

from chess.pgn import read_game

from settings import PROJECT_ROOT_DIR

PGN_PATH = os.path.join(PROJECT_ROOT_DIR, "data", "pgn", "games.pgn")
LABELS_PATH = os.path.join(PROJECT_ROOT_DIR, "data", "pgn", "labels.csv")

pieces_ascii = "KQRBNPkqrbnp"
pieces_unicode = "♚♛♜♝♞♟♔♕♖♗♘♙"
translation_rules = str.maketrans(pieces_ascii, pieces_unicode)

pieaces = {
    ".": 0,
    "P": 1, "N": 3, "B": 3.5, "R": 5, "Q": 9, "K": 10,
    "p": -1, "n": -3, "b": -3.5, "r": -5, "q": -9, "k": -10
}


def show_board(board):
    print(str(board).translate(translation_rules)[::-1])
    print()


def board_tensor(board):
    res = []
    for c in str(board):
        if c == '\n':
            continue
        elif c == ' ':
            continue
        res.append(pieaces[c] / 10)
    return res


def sample_game(game):
    board = game.board()
    samples = []
    for move in game.mainline_moves():
        if not board.turn:
            board.push(move)
            continue
        position = board_tensor(board=board)
        samples.append(position)
        board.push(move)
    return samples


def load_labels():
    game_labels = {}
    with open(LABELS_PATH) as f:
        for event_id, position_scores in csv.reader(f):
            game_labels[event_id] = position_scores
    return game_labels


def parse_labels(position_scores):
    """Turn a space-separated list of centipawn scores (one per ply) into
    White-to-move scores scaled by 1/1000. Stops at the first 'NA'."""
    scores = position_scores.split(' NA')[0].split()
    return [float(x) / 1000 for x in scores[::2]]


def annotated_sample_generator():
    """
    Generates annotated training data from games.pgn. Each game has an
    event number that keys into labels.csv.
    Yields (samples, labels) where samples are White-to-move positions like:
    [[-0.5,-0.3,-0.35,-0.9,-1.0,-0.35,-0.3,-0.5,
     -0.1,-0.1, -0.1,-0.1,-0.1, -0.1,-0.1,-0.1,
        0,   0,   0,    0,   0,    0,   0,   0,
     ...
     0.1, 0.1,  0.1, 0.1, 0.1,  0.1, 0.1, 0.1,
     0.5, 0.3, 0.35, 0.9, 1.0, 0.35, 0.3, 0.5],[..]..]
    and labels of the form:
    [0.024, 0.018, ..]
    Games without labels, or with unparsable labels, are skipped.
    """
    game_labels = load_labels()
    with open(PGN_PATH) as pgn:
        while True:
            game = read_game(pgn)
            if game is None:
                break
            event = game.headers.get("Event")
            if event not in game_labels:
                continue
            try:
                labels = parse_labels(game_labels[event])
            except ValueError:
                continue
            yield sample_game(game), labels
