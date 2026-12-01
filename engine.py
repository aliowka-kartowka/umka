#!/usr/bin/env python3
"""Umka chess engine: speaks the xboard/WinBoard protocol (CECP v2) and a
minimal subset of UCI. The protocol is picked from the first command
("uci" means UCI, anything else xboard).

Debug output goes to stderr, so it never confuses the GUI."""

import os
import signal
import sys

import chess

from settings import MODELS_DIR, DEPTH


def log(*args):
    print(*args, file=sys.stderr, flush=True)


def default_brain():
    # Imported here so torch is only loaded when the engine first thinks,
    # not while the GUI is waiting for the handshake.
    from core.minimax import MiniMax
    from core.umka import Umka
    umka = Umka(os.path.join(MODELS_DIR, "model.pth.tar"),
                training_enabled=False)
    return MiniMax(umka)


def result_line(board):
    """CECP result string for a finished game, e.g. '1-0 {White mates}'."""
    outcome = board.outcome(claim_draw=True)
    if outcome.winner is None:
        reason = outcome.termination.name.replace("_", " ").lower()
        return "1/2-1/2 {Draw by %s}" % reason
    if outcome.winner == chess.WHITE:
        return "1-0 {White mates}"
    return "0-1 {Black mates}"


class UmkaEngine:

    def __init__(self, out=None, brain_factory=default_brain):
        self.out = out or (lambda s: print(s, flush=True))
        self.brain_factory = brain_factory
        self.brain = None
        self.depth = DEPTH
        self.board = chess.Board()
        self.engine_color = chess.BLACK
        self.force = True       # xboard starts in force mode until "new"
        self.done = False       # set by "quit"

    # ---------------------------------------------------------------- utils

    def send(self, s):
        self.out(s)

    def think(self):
        if self.brain is None:
            self.brain = self.brain_factory()
        return self.brain.run(self.board, depth=self.depth)

    def parse_move(self, text):
        """Accept coordinate notation (e2e4, e7e8q) or SAN (Nf3, O-O)."""
        try:
            move = chess.Move.from_uci(text)
            if move in self.board.legal_moves:
                return move
        except ValueError:
            pass
        try:
            return self.board.parse_san(text)
        except ValueError:
            return None

    # --------------------------------------------------------------- xboard

    def maybe_move(self):
        """If it's the engine's turn and the game isn't over, play a move."""
        if self.force or self.board.turn != self.engine_color:
            return
        if self.board.is_game_over(claim_draw=True):
            self.send(result_line(self.board))
            self.force = True
            return
        move = self.think()
        if move is None:
            return
        self.board.push(move)
        self.send("move %s" % move.uci())
        if self.board.is_game_over(claim_draw=True):
            self.send(result_line(self.board))
            self.force = True

    def user_move(self, text):
        move = self.parse_move(text)
        if move is None:
            self.send("Illegal move: %s" % text)
            return
        self.board.push(move)
        if self.board.is_game_over(claim_draw=True):
            self.send(result_line(self.board))
            self.force = True
            return
        self.maybe_move()

    def xboard_command(self, line):
        cmd, _, arg = line.partition(" ")
        arg = arg.strip()

        if cmd == "xboard":
            pass
        elif cmd == "protover":
            self.send('feature myname="Umka" setboard=1 usermove=1 ping=1 '
                      'playother=1 colors=0 sigint=0 sigterm=0 '
                      'analyze=0 done=1')
        elif cmd in ("accepted", "rejected"):
            pass
        elif cmd == "new":
            self.board = chess.Board()
            self.engine_color = chess.BLACK
            self.force = False
            self.depth = DEPTH
        elif cmd == "quit":
            self.done = True
        elif cmd == "force":
            self.force = True
        elif cmd == "go":
            self.force = False
            self.engine_color = self.board.turn
            self.maybe_move()
        elif cmd == "playother":
            self.force = False
            self.engine_color = not self.board.turn
        elif cmd == "white":    # protocol v1: white to move, engine is black
            self.board.turn = chess.WHITE
            self.engine_color = chess.BLACK
        elif cmd == "black":
            self.board.turn = chess.BLACK
            self.engine_color = chess.WHITE
        elif cmd == "usermove":
            self.user_move(arg)
        elif cmd == "setboard":
            try:
                self.board = chess.Board(arg)
            except ValueError:
                self.send("tellusererror Illegal position")
        elif cmd == "undo":
            if self.board.move_stack:
                self.board.pop()
        elif cmd == "remove":
            for _ in range(2):
                if self.board.move_stack:
                    self.board.pop()
        elif cmd == "ping":
            self.send("pong %s" % arg)
        elif cmd == "result":
            self.force = True
        elif cmd == "sd":
            try:
                self.depth = max(1, int(arg))
            except ValueError:
                self.send("Error (bad depth): %s" % line)
        elif cmd in ("?", "level", "st", "time", "otim", "easy", "hard",
                     "post", "nopost", "computer", "random", "name",
                     "rating", "ics", "draw", "hint", "bk", "variant",
                     "memory", "cores", "egtpath", "option", "exit", "."):
            pass    # accepted but not supported / not needed
        else:
            # Without usermove=1 xboard sends bare moves, so try that.
            if self.parse_move(line) is not None:
                self.user_move(line)
            else:
                self.send("Error (unknown command): %s" % line)

    # ------------------------------------------------------------------ uci

    def uci_command(self, line):
        tokens = line.split()
        cmd = tokens[0]

        if cmd == "uci":
            self.send("id name Umka")
            self.send("id author Aliowka")
            self.send("uciok")
        elif cmd == "isready":
            if self.brain is None:
                self.brain = self.brain_factory()
            self.send("readyok")
        elif cmd == "ucinewgame":
            self.board = chess.Board()
        elif cmd == "position":
            self.uci_position(tokens[1:])
        elif cmd == "go":
            if "depth" in tokens:
                i = tokens.index("depth")
                if i + 1 < len(tokens) and tokens[i + 1].isdigit():
                    self.depth = max(1, int(tokens[i + 1]))
            move = None
            if not self.board.is_game_over():
                move = self.think()
            self.send("bestmove %s" % (move.uci() if move else "0000"))
        elif cmd == "quit":
            self.done = True
        # "stop", "setoption", "ponderhit", ... need no action: the search
        # is synchronous and there are no options.

    def uci_position(self, tokens):
        if not tokens:
            return
        if tokens[0] == "startpos":
            board = chess.Board()
            rest = tokens[1:]
        elif tokens[0] == "fen":
            end = tokens.index("moves") if "moves" in tokens else len(tokens)
            try:
                board = chess.Board(" ".join(tokens[1:end]))
            except ValueError:
                log("bad fen: %s" % " ".join(tokens[1:end]))
                return
            rest = tokens[end:]
        else:
            return
        if rest and rest[0] == "moves":
            for text in rest[1:]:
                try:
                    board.push_uci(text)
                except ValueError:
                    log("illegal move in position: %s" % text)
                    return
        self.board = board

    # ------------------------------------------------------------- dispatch

    def run(self, stream):
        protocol = None
        for raw in stream:
            line = raw.strip()
            if not line:
                continue
            log("<", line)
            if protocol is None:
                protocol = "uci" if line == "uci" else "xboard"
            try:
                if protocol == "uci":
                    self.uci_command(line)
                else:
                    self.xboard_command(line)
            except Exception as e:  # never die on one bad command
                log("error handling %r: %r" % (line, e))
                self.send("Error (%s): %s" % (type(e).__name__, line))
            if self.done:
                break


if __name__ == "__main__":
    # We ask xboard not to send SIGINT (sigint=0), but ignore it anyway in
    # case an older GUI does.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    UmkaEngine().run(sys.stdin)
