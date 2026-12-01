import csv
import os

from chess.pgn import read_game

from settings import PROJECT_ROOT_DIR

PGN_PATH = os.path.join(PROJECT_ROOT_DIR, "data", "pgn", "games.pgn")
LABELS_PATH = os.path.join(PROJECT_ROOT_DIR, "data", "pgn", "labels.csv")
LICHESS_EVALS_PATH = os.path.join(PROJECT_ROOT_DIR, "data", "lichess",
                                  "evals.csv")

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


def side_to_move_board(board):
    """The board as seen by the side to move: unchanged when White is to
    move, otherwise mirrored with the colors swapped, so the network always
    sees "White to move". Scores for a flipped board are negated."""
    return board if board.turn else board.mirror()


def board_tensor(board):
    """The board as a list of ENCODING_SIZE floats (one-hot)."""
    res = [0.0] * ENCODING_SIZE
    for i in board_indices(board):
        res[i] = 1.0
    return res


def sample_game(game, scores):
    """Pair every position of a game with its score.

    scores holds one centipawn score per ply, from White's point of view,
    for the position AFTER that ply (scores[k] follows move k + 1); 'NA'
    marks forced mates. Each position is returned from the side to move's
    point of view (see side_to_move_board), as board_indices(), with its
    score negated when the board was flipped and scaled by 1/1000.
    """
    board = game.board()
    samples, labels = [], []
    for move, score in zip(game.mainline_moves(), scores):
        board.push(move)
        if score == "NA":
            continue
        cp = float(score) / 1000
        samples.append(board_indices(side_to_move_board(board)))
        labels.append(cp if board.turn else -cp)
    return samples, labels


def load_labels():
    game_labels = {}
    with open(LABELS_PATH) as f:
        for event_id, position_scores in csv.reader(f):
            game_labels[event_id] = position_scores
    return game_labels


def annotated_sample_generator():
    """
    Generates annotated training data from games.pgn. Each game has an
    event number that keys into labels.csv.
    Yields (samples, labels) per game: every position after a move, as
    one-hot indices from board_indices() seen from the side to move,
    e.g. [3, 13, 26, ..], and its score for the side to move in
    centipawns / 1000, e.g. [0.024, -0.018, ..].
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
                yield sample_game(game, game_labels[event].split())
            except ValueError:
                continue


def fen_sample(fen, cp):
    """One Lichess evaluation ("fen,cp" from data/fetch_lichess_evals.py) as
    (board_indices, label), seen from the side to move exactly like
    sample_game(). Parses the FEN directly, which is much faster than
    building a chess.Board for millions of positions."""
    placement, turn = fen.split(" ", 2)[:2]
    white_to_move = turn == "w"
    indices = []
    for rank_from_top, row in enumerate(placement.split("/")):
        rank = 7 - rank_from_top
        file = 0
        for c in row:
            if c.isdigit():
                file += int(c)
                continue
            square = rank * 8 + file
            if not white_to_move:
                # Mirror vertically and swap colors, as chess.Board.mirror().
                square ^= 56
                c = c.swapcase()
            indices.append(square * 12 + PIECE_INDEX[c])
            file += 1
    label = cp / 1000
    return indices, label if white_to_move else -label


def lichess_eval_samples(path=LICHESS_EVALS_PATH):
    """Yield (board_indices, label) for every line of a Lichess evaluations
    CSV written by data/fetch_lichess_evals.py. Positions that cannot
    occur in a game (made in the board editor: more than 32 pieces, or not
    exactly one king per side) are skipped."""
    with open(path) as f:
        for line in f:
            fen, cp = line.rsplit(",", 1)
            placement = fen.split(" ", 1)[0]
            if placement.count("K") != 1 or placement.count("k") != 1:
                continue
            indices, label = fen_sample(fen, int(cp))
            if len(indices) <= 32:
                yield indices, label
