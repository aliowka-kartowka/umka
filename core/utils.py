import csv
import os

from chess.pgn import read_game

from settings import PROJECT_ROOT_DIR

PGN_PATH = os.path.join(PROJECT_ROOT_DIR, "data", "pgn", "games.pgn")
LABELS_PATH = os.path.join(PROJECT_ROOT_DIR, "data", "pgn", "labels.csv")

pieces_ascii = "KQRBNPkqrbnp"
pieces_unicode = "♚♛♜♝♞♟♔♕♖♗♘♙"
translation_rules = str.maketrans(pieces_ascii, pieces_unicode)

# One-hot board encoding: 12 piece types x 64 squares. Input
# square * 12 + PIECE_INDEX[symbol] is 1 when that piece stands on that
# square (a1 = 0 ... h8 = 63), everything else is 0.
PIECE_INDEX = {symbol: i for i, symbol in enumerate("PNBRQKpnbrqk")}
ENCODING_SIZE = 64 * 12


def show_board(board):
    print(str(board).translate(translation_rules)[::-1])
    print()


def board_indices(board):
    """Positions of the 1s in the one-hot encoding of the board."""
    return [square * 12 + PIECE_INDEX[piece.symbol()]
            for square, piece in board.piece_map().items()]


def board_tensor(board):
    """The board as a list of ENCODING_SIZE floats (one-hot)."""
    res = [0.0] * ENCODING_SIZE
    for i in board_indices(board):
        res[i] = 1.0
    return res


def sample_game(game):
    """White-to-move positions of a game, each given as board_indices()
    (compact; expand with board_tensor() or a scatter)."""
    board = game.board()
    samples = []
    for move in game.mainline_moves():
        if not board.turn:
            board.push(move)
            continue
        samples.append(board_indices(board))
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
    Yields (samples, labels) where samples are White-to-move positions, each
    a list of one-hot indices from board_indices(), e.g. [3, 13, 26, ..],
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
