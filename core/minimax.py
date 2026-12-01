import chess

MATE_SCORE = 1000.0


class MiniMax:
    """Alpha-beta search. Scores are from the point of view of the side
    that is to move at the root, so the engine plays both colors."""

    def __init__(self, umka):
        self.umka = umka
        self.sign = 1

    def evaluate(self, board, ply):
        if board.is_checkmate():
            # The side to move is mated. Prefer faster mates.
            score = -MATE_SCORE + ply
            return score if board.turn == self.root_turn else -score
        if board.is_game_over():
            return 0.0
        return self.sign * self.umka.evaluate(board)

    def min_play(self, board, depth, alpha, beta, ply):
        if depth <= 0 or board.is_game_over():
            return self.evaluate(board, ply)

        value = float('inf')
        for move in board.legal_moves:
            board.push(move)
            value = min(value,
                        self.max_play(board, depth - 1, alpha, beta, ply + 1))
            board.pop()
            if value <= alpha:
                return value
            beta = min(beta, value)
        return value

    def max_play(self, board, depth, alpha, beta, ply):
        if depth <= 0 or board.is_game_over():
            return self.evaluate(board, ply)

        value = float('-inf')
        for move in board.legal_moves:
            board.push(move)
            value = max(value,
                        self.min_play(board, depth - 1, alpha, beta, ply + 1))
            board.pop()
            if value >= beta:
                return value
            alpha = max(alpha, value)
        return value

    def run(self, board, depth):
        """Return the best move for the side to move, or None if the game
        is over."""
        self.root_turn = board.turn
        self.sign = 1 if board.turn == chess.WHITE else -1
        best_val = float('-inf')
        beta = float('inf')
        best_move = None
        for move in board.legal_moves:
            board.push(move)
            value = self.min_play(board, depth - 1, best_val, beta, 1)
            board.pop()
            if best_move is None or value > best_val:
                best_val = value
                best_move = move
        return best_move
