"""Download Stockfish-evaluated positions from the Lichess evaluation
database (https://database.lichess.org/, CC0) for training.

The full database is 22.5 GB compressed (418M positions). It is streamed
and decompressed on the fly, and the download stops after --positions
lines, so only the start of the file is transferred.

Each position is written as one CSV line, "fen,cp": the FEN (pieces, side
to move, castling, en passant) and the deepest evaluation's best line in
centipawns from White's point of view. Forced mates become +-MATE_CP.

    python data/fetch_lichess_evals.py                       # 10M positions
    python data/fetch_lichess_evals.py --positions 100000    # quick test
"""
import argparse
import io
import json
import os
import sys
import time
import urllib.request

import zstandard

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
DEFAULT_OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "lichess", "evals.csv")
MATE_CP = 10000  # 100 pawns: far beyond the clip used in training


def best_cp(evals):
    """Centipawns of the deepest evaluation's first line, White's view."""
    pv = max(evals, key=lambda e: e["depth"])["pvs"][0]
    if "cp" in pv:
        return pv["cp"]
    return MATE_CP if pv["mate"] > 0 else -MATE_CP


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--positions", type=int, default=10_000_000)
    parser.add_argument("--out", default=DEFAULT_OUT)
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    tmp = args.out + ".part"
    start = time.time()
    written = 0
    request = urllib.request.Request(URL, headers={"User-Agent": "umka"})
    with urllib.request.urlopen(request) as response, \
            open(tmp, "w") as out:
        reader = zstandard.ZstdDecompressor().stream_reader(response)
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            position = json.loads(line)
            if not position.get("evals"):
                continue
            out.write("%s,%d\n" % (position["fen"],
                                   best_cp(position["evals"])))
            written += 1
            if written % 500_000 == 0:
                elapsed = time.time() - start
                print("  %d/%d positions, %.0fs elapsed, ~%.0fs left"
                      % (written, args.positions, elapsed,
                         elapsed / written * (args.positions - written)),
                      flush=True)
            if written >= args.positions:
                break
    os.replace(tmp, args.out)
    print("wrote %d positions to %s in %.0fs"
          % (written, args.out, time.time() - start), flush=True)


if __name__ == "__main__":
    sys.exit(main())
