#!/bin/sh
# Pack the code and training data that colab/umka_colab.ipynb needs into
# colab/umka_colab.zip. Run from anywhere: sh colab/make_bundle.sh
set -e
cd "$(dirname "$0")/.."
rm -f colab/umka_colab.zip
zip -q -r colab/umka_colab.zip settings.py train_umka.py core/*.py data/pgn
ls -lh colab/umka_colab.zip
