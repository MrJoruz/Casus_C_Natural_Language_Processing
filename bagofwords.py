#!/usr/bin/env python3
"""Bag-of-words representatie van documenten (les 2, casus NLP).

Elke regel in een .txt-bestand is een document. Alle invoerbestanden worden
samen verwerkt: een tokenisatie en (bij TF-IDF) een documentfrequentie over
alle documenten van alle bestanden.

Voorbeelden:
    bagofwords kanker.txt overig.txt --type tfidf
    bagofwords kanker.txt overig.txt -t multihot -n 2000 -s output/bagofwords/abstracts.enc
    bagofwords kanker.txt -e nl.enc -t count -o kanker_count.bow
"""

import argparse
import sys
from pathlib import Path
import datetime
from zoneinfo import ZoneInfo
import math
from collections import Counter

import nlp

# Standaardwaarden van de tokenizer-opties, gelijk aan die van tokenize.
# Ze staan hier apart omdat de argumenten zelf default=None hebben, zodat
# te zien is of de gebruiker ze opgaf (zie de controle met -e hieronder).
DEFAULT_VOCAB_SIZE = 1000
DEFAULT_MIN_FREQ = 2
DEFAULT_PUNCTUATION = "keep"

def parse_args(argv=None):
    """Bouw de command-line interface, lees de argumenten in en controleer ze."""
    parser = argparse.ArgumentParser(
        prog="bagofwords",
        description="Zet documenten (een per regel) uit een of meer .txt-bestanden "
                    "om in bag-of-words vectoren en schrijf per bestand een "
                    ".bow-bestand. Alle bestanden worden gezamenlijk verwerkt: "
                    "een tokenisatie voor alles, en TF-IDF over alle documenten.",
        epilog="Zonder -e wordt een nieuwe byte-pair encoding geleerd uit alle "
               "invoerbestanden samen.",
    )
    parser.add_argument("-v", "--verbose", action="store_true",
                        help="toon voortgang en statistieken op stderr")

    parser.add_argument("inputs", nargs="+", type=Path, metavar="TXT",
                        help="tekstbestand(en) met een document per regel")
    parser.add_argument("-t", "--type", choices=["multihot", "count", "frequency", "tfidf"],
                        default="tfidf",
                        help="soort encoding: multi-hot (0/1), aantallen, fracties "
                             "of TF-IDF (standaard: %(default)s)")
    parser.add_argument("-o", "--output", type=Path, metavar="BOW",
                        help="uitvoerbestand; alleen bij precies een invoer "
                             "(standaard: output/bagofwords/<invoer>.bow)")

    # --- tokenisatie ----------------------------------------------------------
    tok = parser.add_argument_group(
        "tokenisatie",
        "Gebruik een bestaande encoding met -e, of leer een nieuwe met de "
        "overige opties (die mogen dan niet samen met -e).",
    )
    tok.add_argument("-e", "--encoding", type=Path, metavar="ENC",
                     help="bestaande byte-pair encoding (.enc) gebruiken")
    tok.add_argument("-n", "--vocab-size", type=int, metavar="N",
                     help=f"maximaal aantal verschillende tokens (standaard: {DEFAULT_VOCAB_SIZE})")
    tok.add_argument("-m", "--min-freq", type=int, metavar="K",
                     help="minimale frequentie van een paar om samen te voegen "
                          f"(standaard: {DEFAULT_MIN_FREQ})")
    tok.add_argument("-l", "--lowercase", action="store_true", default=None,
                     help="zet alle tekst om naar kleine letters")
    tok.add_argument("-p", "--punctuation", choices=["keep", "strip"],
                     help="interpunctie als eigen tokens behouden of verwijderen "
                          f"(standaard: {DEFAULT_PUNCTUATION})")
    tok.add_argument("-s", "--save-encoding", type=Path, metavar="ENC",
                     help="sla de nieuw geleerde encoding op als .enc, zodat je "
                          "hem later weer met -e kunt gebruiken")

    args = parser.parse_args(argv)

    # controles die argparse zelf niet doet
    files = list(args.inputs) + ([args.encoding] if args.encoding else [])
    for path in files:
        if not path.is_file():
            parser.error(f"bestand '{path}' bestaat niet")
    if args.output and len(args.inputs) > 1:
        parser.error("-o/--output kan alleen gebruikt worden met precies een invoerbestand")

    training_options = {
        "-n/--vocab-size": args.vocab_size,
        "-m/--min-freq": args.min_freq,
        "-l/--lowercase": args.lowercase,
        "-p/--punctuation": args.punctuation,
        "-s/--save-encoding": args.save_encoding,
    }
    if args.encoding:
        given = [name for name, value in training_options.items() if value is not None]
        if given:
            parser.error(f"{', '.join(given)} kan niet samen met -e/--encoding; "
                         "die instellingen staan al in het .enc-bestand")
    else:
        # standaardwaarden pas hier invullen, na de controle hierboven
        if args.vocab_size is None:
            args.vocab_size = DEFAULT_VOCAB_SIZE
        if args.min_freq is None:
            args.min_freq = DEFAULT_MIN_FREQ
        if args.punctuation is None:
            args.punctuation = DEFAULT_PUNCTUATION
        args.lowercase = bool(args.lowercase)
        if args.vocab_size < 2:
            parser.error("--vocab-size moet minstens 2 zijn")
        if args.min_freq < 1:
            parser.error("--min-freq moet minstens 1 zijn")

    return args

def multihot(tokens, vocab):
    for documenten in tokens.values():  # Kanker of niet kanker bestand
        for document in documenten: # pubmed abstract
            vector = []

            for word in vocab:
                if word in document:
                    vector.append(1)
                else:
                    vector.append(0)

            # print(vector) # Zou dit alleen aanroepen met n lage vocab size haha
    return

def count(tokens, vocab):
    for documenten in tokens.values():
        for document in documenten:
            vector = []

            for word in vocab:
                count = document.count(word)
                vector.append(count)

            # print(vector) # Idem als bij multihot

def frequency(tokens, vocab):
    for documenten in tokens.values():
        for document in documenten:
            vector = []

            for word in vocab:
                count = document.count(word)
                frequency = count / len(document)
                vector.append(round(frequency, 3))

            print(vector)

def tf_idf(tokens, vocab):
    documenten = [document for documenten in tokens.values() for document in documenten]
    N = len(documenten)

    df = Counter()
    for document in documenten:
        df.update(set(document))

    idf = {word: math.log(N / df[word]) for word in vocab}

    vectoren = []
    for document in documenten:
        telling = Counter(document)
        n_d = len(document)
        vectoren.append([round(telling[word] / n_d * idf[word], 3) for word in vocab])

    for vector in vectoren:
        print(vector)

def read_documents(path):
    """Lees een .txt-bestand in als lijst documenten: een per niet-lege regel."""
    with open(path, encoding="utf-8") as f:
        return [regel.strip() for regel in f if regel.strip()]

def main(argv=None):
    args = parse_args(argv)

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
            log(f"encoding opgeslagen -> {args.save_encoding}")

    # Elk document apart omzetten in token-ID's (encode werkt per document)
    tokens = {path: [tokenizer.encode(doc) for doc in docs]
              for path, docs in documents.items()}

    vocabulary = sorted(set(
        word
        for documenten in tokens.values()
        for document in documenten
        for word in document
    ))

    if args.type == 'multihot':
        multihot(tokens, vocabulary)
    elif args.type == 'count':
        count(tokens, vocabulary)
    elif args.type == 'frequency':
        frequency(tokens, vocabulary)
    elif args.type == 'tfidf':
        tf_idf(tokens, vocabulary)



    # --- bag-of-words -------------------------------------------------------
    # TODO: hier de vectoren berekenen met args.type (multihot/count/frequency/tfidf).
    # Bij tfidf moet de documentfrequentie over ALLE documenten van alle bestanden
    # geteld worden, dus over alle lijsten in `tokens` samen, niet per bestand.
    # De vectorlengte is len(tokenizer): een positie per token-ID.
    raise NotImplementedError("bag-of-words berekening nog niet geschreven")

    for path in args.inputs:
        output = args.output or Path("output/bagofwords") / path.with_suffix(".bow").name
        output.parent.mkdir(parents=True, exist_ok=True)
        # TODO: vectoren van dit bestand wegschrijven naar `output` (eigen .bow-formaat)
        log(f"{path}: {len(tokens[path])} documenten -> {output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())