#!/usr/bin/env python3
"""Bag-of-words representatie van documenten (les 2, casus NLP).

Elke regel in een .txt-bestand is een document. Alle invoerbestanden worden
samen verwerkt, met één tokenisatie en (bij TF-IDF) één documentfrequentie over
alle documenten van alle bestanden.

Voorbeelden
    bagofwords kanker.txt overig.txt --type tfidf
    bagofwords kanker.txt overig.txt -t multihot -n 2000 -s abstracts.enc
    bagofwords kanker.txt -e nl.enc -t count -o kanker_count.bow
"""

import argparse
import sys
from pathlib import Path
import datetime
from zoneinfo import ZoneInfo

import nlp


def parse_args():
    """Bouw de command-line interface, lees de argumenten in en controleer ze."""
    parser = argparse.ArgumentParser(
        prog="bagofwords",
        description="Zet documenten (een per regel) uit een of meer .txt-bestanden "
                    "om in bag-of-words vectoren en schrijf per bestand een "
                    ".bow-bestand. Alle bestanden worden gezamenlijk verwerkt, "
                    "met een tokenisatie voor alles en TF-IDF over alle documenten.",
        epilog="Zonder -e wordt een nieuwe byte-pair encoding geleerd uit alle "
               "invoerbestanden samen. Met -e worden -n, -m, -l en -p genegeerd.",
    )
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="toon voortgang en statistieken op stderr")

    parser.add_argument("inputs", nargs="+", type=Path, metavar="TXT",
                        help="tekstbestand(en) met een document per regel")
    parser.add_argument("-t", "--type", choices=["multihot", "count", "frequency", "tfidf"],
                        default="tfidf",
                        help="soort encoding, multi-hot (0/1), aantallen, fracties "
                             "of TF-IDF (standaard %(default)s)")
    parser.add_argument("-o", "--output", type=Path, metavar="BOW",
                        help="uitvoerbestand, alleen bij precies een invoer "
                             "(standaard output/bow/<invoer>.bow)")

    # --- tokenisatie ----------------------------------------------------------
    tok = parser.add_argument_group(
        "tokenisatie",
        "Gebruik een bestaande encoding met -e, of leer een nieuwe met de "
        "overige opties.",
    )
    tok.add_argument("-e", "--encoding", type=Path, metavar="ENC",
                     help="bestaande byte-pair encoding (.enc) gebruiken")
    tok.add_argument("-n", "--vocab-size", type=int, default=1000, metavar="N",
                     help="maximaal aantal verschillende tokens (standaard %(default)s)")
    tok.add_argument("-m", "--min-freq", type=int, default=2, metavar="K",
                     help="minimale frequentie van een paar om samen te voegen "
                          "(standaard %(default)s)")
    tok.add_argument("-l", "--lowercase", action="store_true",
                     help="zet alle tekst om naar kleine letters")
    tok.add_argument("-p", "--punctuation", choices=["keep", "strip"], default="keep",
                     help="interpunctie als eigen tokens behouden of verwijderen "
                          "(standaard %(default)s)")
    tok.add_argument("-s", "--save-encoding", type=Path, metavar="ENC",
                     help="sla de nieuw geleerde encoding op als .enc, zodat je "
                          "hem later weer met -e kunt gebruiken")

    args = parser.parse_args()

    # controles die argparse zelf niet doet
    if args.output and len(args.inputs) > 1:
        parser.error("-o/--output kan alleen gebruikt worden met precies een invoerbestand")

    return args


def read_documents(path):
    """Lees een .txt-bestand in als lijst documenten: een per niet-lege regel."""
    with open(path, encoding="utf-8") as f:
        return [regel.strip() for regel in f if regel.strip()]


def write_vectors(path, vectoren):
    """Schrijf een vector per regel, met spaties tussen de getallen."""
    with open(path, "w", encoding="utf-8") as f:
        for vector in vectoren:
            # Hele getallen (multihot, count) zonder decimalen, de rest afgerond op 3 decimalen
            f.write(" ".join(str(round(waarde, 3)) for waarde in vector) + "\n")


def main():
    args = parse_args()

    def log(message):
        if args.verbose:
            timestamp = datetime.datetime.now(ZoneInfo("Europe/Amsterdam")).strftime("%Y-%m-%d %H:%M:%S %Z")
            message = f"[{timestamp}] {message}"
            print(message, file=sys.stderr)

    # Alle documenten per bestand inlezen; de volgorde van args.inputs blijft behouden
    documents = {path: read_documents(path) for path in args.inputs}
    log(", ".join(f"{path}: {len(docs)} documenten" for path, docs in documents.items()))

    # --- tokenizer: laden of leren uit alle bestanden samen (hergebruik nlp) ---
    if args.encoding:
        tokenizer = nlp.BPETokenizer.load(args.encoding)
        log(f"encoding geladen uit {args.encoding} ({len(tokenizer)} tokens)")
    else:
        tokenizer = nlp.BPETokenizer(lowercase=args.lowercase,
                                     punctuation=args.punctuation)
        alle_tekst = "\n".join(doc for docs in documents.values() for doc in docs)
        tokenizer.fit(alle_tekst, max_tokens=args.vocab_size, min_freq=args.min_freq)
        log(f"{len(tokenizer)} tokens geleerd uit alle invoer")
        if args.save_encoding:
            args.save_encoding.parent.mkdir(parents=True, exist_ok=True)
            tokenizer.save(args.save_encoding)

    # Elk document apart omzetten in token-ID's (encode werkt per document)
    tokens = {path: [tokenizer.encode(doc) for doc in docs]
              for path, docs in documents.items()}

    # --- bag-of-words -------------------------------------------------------
    # De vectorlengte is len(tokenizer): een positie per token-ID.
    vocab_size = len(tokenizer)

    if args.type == "tfidf":
        # Bij tfidf moet de documentfrequentie over ALLE documenten van alle bestanden
        # geteld worden, dus over alle lijsten in `tokens` samen, niet per bestand.
        alle_documenten = [document for documenten in tokens.values() for document in documenten]
        alle_vectoren = nlp.tf_idf(alle_documenten, vocab_size)

        # Daarna de vectoren weer verdelen over de bestanden, in dezelfde volgorde
        vectoren = {}
        start = 0
        for path, documenten in tokens.items():
            vectoren[path] = alle_vectoren[start:start + len(documenten)]
            start += len(documenten)
    else:
        # Bij de andere types is elk document los te berekenen
        if args.type == "multihot":
            functie = nlp.multihot
        elif args.type == "count":
            functie = nlp.count
        elif args.type == "frequency":
            functie = nlp.frequency

        vectoren = {path: [functie(document, vocab_size) for document in documenten]
                    for path, documenten in tokens.items()}

    for path in args.inputs:
        output = args.output or Path("output/bow") / path.with_suffix(".bow").name
        output.parent.mkdir(parents=True, exist_ok=True)

        write_vectors(output, vectoren[path])
        log(f"{path}: {len(tokens[path])} documenten -> {output}")


if __name__ == "__main__":
    main()