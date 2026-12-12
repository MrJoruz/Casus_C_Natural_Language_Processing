#!/usr/bin/env python3
"""n-gram language model (les 3, casus NLP).

Voorbeeld
    ngram output/tokenize/kanker_nl.tok -n 3 -l 200
"""

import argparse
import datetime
import random
import sys
from pathlib import Path

import nlp


def parse_args():
    parser = argparse.ArgumentParser(
        prog="ngram",
        description="Train een n-gram language model op een of meer .tok-bestanden "
                    "en genereer daarmee een nieuwe reeks tokens (.tok -> .tok).",
    )
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="toon voortgang en statistieken op stderr")
    parser.add_argument("inputs", nargs="+", type=Path, metavar="TOK",
                        help="tokenbestand(en) om het model op te trainen")
    parser.add_argument("-n", type=int, default=3,
                        help="orde van het model, dus n-1 tokens context (standaard %(default)s)")
    parser.add_argument("-l", "--length", type=int, default=100,
                        help="aantal tokens om te genereren (standaard %(default)s)")
    parser.add_argument("-o", "--output", type=Path,
                        help="uitvoerbestand (standaard output/tokenize/<eerste invoer>_<n>gram.tok)")
    parser.add_argument("-s", "--seed", type=int,
                        help="seed voor de toevalsgenerator, voor herhaalbare uitvoer")
    return parser.parse_args()


def main():
    args = parse_args()

    def log(message):
        if args.verbose:
            timestamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
            message = f"[{timestamp}] {message}"
            print(message, file=sys.stderr)

    random.seed(args.seed)  # zonder --seed is dit None en wordt de uitvoer elke keer anders

    # Elk bestand apart trainen, zodat er geen n-grams over de grens tussen twee bestanden ontstaan
    model = nlp.NGramModel(args.n)
    for path in args.inputs:
        model.fit(nlp.read_tokens(path))

    tokens = model.sample(args.length)

    # Standaard in output/tokenize/
    eerste = args.inputs[0]
    output = args.output or Path("output/tokenize") / f"{eerste.stem}_{args.n}gram.tok"
    output.parent.mkdir(parents=True, exist_ok=True)
    nlp.write_tokens(output, tokens)
    log(f"{len(tokens)} tokens gegenereerd -> {output}")


if __name__ == "__main__":
    main()