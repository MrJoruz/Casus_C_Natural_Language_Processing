#!/usr/bin/env python3
"""n-gram language model (les 3, casus NLP).

Voorbeeld
    ngram output/tokenize/kanker_nl.tok -n 3 -l 200
"""

import argparse
import random
from pathlib import Path

import nlp


def parse_args():
    parser = argparse.ArgumentParser(
        prog="ngram",
        description="Train een n-gram language model op een of meer .tok-bestanden "
                    "en genereer daarmee een nieuwe reeks tokens (.tok -> .tok).",
    )
    parser.add_argument("inputs", nargs="+", type=Path, metavar="TOK",
                        help="tokenbestand(en) om het model op te trainen")
    parser.add_argument("-n", type=int, default=3,
                        help="orde van het model, dus n-1 tokens context (standaard %(default)s)")
    parser.add_argument("-l", "--length", type=int, default=100,
                        help="aantal tokens om te genereren (standaard %(default)s)")
    parser.add_argument("-o", "--output", type=Path,
                        help="uitvoerbestand (standaard <eerste invoer>_<n>gram.tok)")
    parser.add_argument("-s", "--seed", type=int,
                        help="seed voor de toevalsgenerator, voor herhaalbare uitvoer")
    return parser.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)  # zonder --seed is dit None en wordt de uitvoer elke keer anders

    # Elk bestand apart trainen, zodat er geen n-grams over de grens tussen twee bestanden ontstaan
    model = nlp.NGramModel(args.n)
    for path in args.inputs:
        model.fit(nlp.read_tokens(path))

    tokens = model.sample(args.length)

    # Standaard naast het eerste invoerbestand, bijv. kanker_nl.tok -> kanker_nl_3gram.tok
    output = args.output or args.inputs[0].with_name(f"{args.inputs[0].stem}_{args.n}gram.tok")
    nlp.write_tokens(output, tokens)
    print(f"{len(tokens)} tokens gegenereerd -> {output}")


if __name__ == "__main__":
    main()