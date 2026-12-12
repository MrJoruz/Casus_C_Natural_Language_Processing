#!/usr/bin/env python3
"""Embeddings leren met een CBOW-model (les 4, casus NLP).

Voorbeeld
    embed output/tokenize/kanker_nl.tok -n 2 -H 50 -e output/encode/kanker_nl.enc
"""

import argparse
import datetime
import sys
from pathlib import Path

import nlp


def parse_args():
    parser = argparse.ArgumentParser(
        prog="embed",
        description="Train een CBOW embedding model op een .tok-bestand en schrijf "
                    "per token de embedding vector naar een .emb-bestand (.tok -> .emb).",
    )
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="toon voortgang en statistieken op stderr")
    parser.add_argument("input", type=Path, metavar="TOK",
                        help="tokenbestand om het model op te trainen")
    parser.add_argument("-n", type=int, default=2,
                        help="aantal tokens links en rechts van het middelste token "
                             "(standaard %(default)s)")
    parser.add_argument("-H", "--hidden", type=int, default=50,
                        help="aantal neuronen in de verborgen laag, dus de lengte van "
                             "elke embedding vector (standaard %(default)s)")
    parser.add_argument("-e", "--encoding", type=Path, metavar="ENC",
                        help="byte-pair encoding (.enc), om de tekst van elk token "
                             "mee te schrijven in het .emb-bestand")
    parser.add_argument("-i", "--max-iter", type=int, default=200,
                        help="maximaal aantal trainingsrondes (standaard %(default)s)")
    parser.add_argument("-o", "--output", type=Path,
                        help="uitvoerbestand (standaard output/embed/<invoer>.emb)")
    parser.add_argument("-s", "--seed", type=int,
                        help="seed voor herhaalbare resultaten")
    return parser.parse_args()


def main():
    args = parse_args()

    def log(message):
        if args.verbose:
            timestamp = datetime.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z")
            message = f"[{timestamp}] {message}"
            print(message, file=sys.stderr)

    # read_tokens leest elke regel als tekst, het model heeft getallen nodig
    tokens = [int(token) for token in nlp.read_tokens(args.input)]

    embeddings = nlp.train_embeddings(tokens, n=args.n, hidden=args.hidden,
                                      max_iter=args.max_iter, seed=args.seed)

    # Met -e kan de tekst van elk token erbij geschreven worden, wat het .emb-bestand leesbaar maakt
    tokenizer = nlp.BPETokenizer.load(args.encoding) if args.encoding else None

    output = args.output or Path("output/embed") / args.input.with_suffix(".emb").name
    output.parent.mkdir(parents=True, exist_ok=True)
    nlp.write_embeddings(output, embeddings, tokenizer)
    log(f"{len(embeddings)} embeddings van lengte {args.hidden} -> {output}")


if __name__ == "__main__":
    main()