#!/usr/bin/env python3
"""Maak een PubMed-corpus voor les 2: n abstracts over kanker en n zonder kanker.

Elk document is "titel abstract" op een eigen regel. De artikelen komen via de
NCBI E-utilities API (esearch + efetch); alleen de standaardbibliotheek wordt gebruikt.

Gebruik vanaf de command line:
    python maak_corpus.py -o data -n 2000

Gebruik vanuit een notebook:
    from maak_corpus import maak_corpus
    maak_corpus("data", n=2000)

Uitvoer in de uitvoermap:
    kanker.txt       n documenten over kanker
    niet_kanker.txt  n documenten zonder relatie met kanker
    pmids.tsv        pmid<TAB>klasse, om elk document terug te vinden in PubMed
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

BASE = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
PAUZE = 0.4             # NCBI staat zonder API-key max. 3 verzoeken per seconde toe
BATCH = 200             # aantal artikelen per efetch-verzoek
MIN_ABSTRACT_LEN = 800  # kortere "abstracts" zijn meestal geen echte onderzoeksabstracts
RESERVE = 1.6           # vraag 60% extra ids op, want een deel valt af bij het filteren

# Alleen onderzoeksartikelen uit 2023, in het Engels, met abstract
BASIS = ("hasabstract AND english[la] AND 2023[dp] AND journal article[pt] "
         "NOT (editorial[pt] OR comment[pt] OR letter[pt] OR review[pt] "
         "OR case reports[pt] OR news[pt])")

ZOEKTERMEN = {
    # Kanker als hoofdonderwerp (MeSH Major Topic)
    "kanker": f"neoplasms[MeSH Major Topic] AND {BASIS}",
    # Geen kanker-MeSH-term en geen kankerwoorden in titel of abstract
    "niet_kanker": (f"{BASIS} NOT neoplasms[MeSH Terms] "
                    "NOT (cancer*[tiab] OR tumor*[tiab] OR tumour*[tiab] OR carcinoma*[tiab] "
                    "OR oncolog*[tiab] OR malignan*[tiab] OR metasta*[tiab] OR leukemia[tiab] "
                    "OR lymphoma[tiab] OR melanoma[tiab] OR sarcoma[tiab])"),
}

# Extra controle op de tekst zelf voor de niet-kankerklasse
VERBODEN = {"niet_kanker": ("cancer", "tumor", "tumour", "carcinoma")}


def schoon(tekst):
    """Vervang alle witruimte (ook regeleinden) door een spatie, zodat een document één regel is."""
    return re.sub(r"\s+", " ", tekst).strip()


def api(endpoint, params, pogingen=3):
    """Eén E-utilities-verzoek (POST), met een paar nieuwe pogingen bij een netwerkfout."""
    data = urllib.parse.urlencode(params).encode()
    for poging in range(1, pogingen + 1):
        try:
            with urllib.request.urlopen(BASE + endpoint, data=data, timeout=120) as resp:
                antwoord = resp.read()
            time.sleep(PAUZE)
            return antwoord
        except (urllib.error.URLError, TimeoutError) as fout:
            if poging == pogingen:
                raise
            print(f"  netwerkfout ({fout}), opnieuw proberen...", file=sys.stderr)
            time.sleep(2 * poging)


def zoek_ids(zoekterm, aantal):
    """esearch: de eerste `aantal` PMIDs (PubMed-volgorde, nieuwste eerst)."""
    antwoord = api("esearch.fcgi", {"db": "pubmed", "term": zoekterm,
                                    "retmax": aantal, "retmode": "json"})
    resultaat = json.loads(antwoord)["esearchresult"]
    return resultaat["idlist"], int(resultaat["count"])


def haal_op(ids):
    """efetch: geeft {pmid: (titel, abstract)} voor een lijst PMIDs."""
    root = ET.fromstring(api("efetch.fcgi", {"db": "pubmed", "id": ",".join(ids),
                                             "rettype": "abstract", "retmode": "xml"}))
    records = {}
    for artikel in root.iter("PubmedArticle"):
        pmid = artikel.findtext("MedlineCitation/PMID", "").strip()
        titel_el = artikel.find("MedlineCitation/Article/ArticleTitle")
        # itertext() neemt ook tekst binnen tags als <i> en <sup> mee
        titel = schoon("".join(titel_el.itertext())) if titel_el is not None else ""
        delen = [schoon("".join(el.itertext()))
                 for el in artikel.findall("MedlineCitation/Article/Abstract/AbstractText")]
        records[pmid] = (titel, " ".join(d for d in delen if d))
    return records


def verzamel(klasse, n):
    """Verzamel n geldige documenten voor één klasse; geeft [(pmid, document), ...]."""
    ids, totaal = zoek_ids(ZOEKTERMEN[klasse], int(n * RESERVE))
    print(f"[{klasse}] {totaal} hits in PubMed, {len(ids)} opgevraagd", file=sys.stderr)

    verboden = VERBODEN.get(klasse, ())
    geldig, gezien = [], set()
    for start in range(0, len(ids), BATCH):
        batch = ids[start:start + BATCH]
        records = haal_op(batch)
        for pmid in batch:  # PubMed-volgorde aanhouden
            if pmid in gezien or pmid not in records:
                continue
            gezien.add(pmid)
            titel, abstract = records[pmid]
            if not titel or len(abstract) < MIN_ABSTRACT_LEN:
                continue
            document = schoon(f"{titel} {abstract}")
            if any(woord in document.lower() for woord in verboden):
                continue
            geldig.append((pmid, document))
            if len(geldig) == n:
                print(f"[{klasse}] {n} documenten verzameld", file=sys.stderr)
                return geldig
        print(f"[{klasse}] {len(geldig)}/{n} na {start + len(batch)} artikelen", file=sys.stderr)

    print(f"WAARSCHUWING [{klasse}]: maar {len(geldig)} van {n} documenten gevonden; "
          f"verhoog RESERVE", file=sys.stderr)
    return geldig


def maak_corpus(uitvoermap=".", n=2000):
    """Verzamel beide klassen en schrijf kanker.txt, niet_kanker.txt en pmids.tsv."""
    uitvoermap = Path(uitvoermap)
    uitvoermap.mkdir(parents=True, exist_ok=True)

    corpus = {klasse: verzamel(klasse, n) for klasse in ZOEKTERMEN}

    for klasse, documenten in corpus.items():
        with open(uitvoermap / f"les_2_{klasse}.txt", "w", encoding="utf-8", newline="\n") as f:
            f.writelines(document + "\n" for _, document in documenten)
    with open(uitvoermap / "les_2_pmids.tsv", "w", encoding="utf-8", newline="\n") as f:
        f.write("pmid\tklasse\n")
        for klasse, documenten in corpus.items():
            f.writelines(f"{pmid}\t{klasse}\n" for pmid, _ in documenten)

    return {klasse: len(documenten) for klasse, documenten in corpus.items()}


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Download een PubMed-corpus met n abstracts over kanker en n "
                    "zonder kanker (onderzoeksartikelen uit 2023, Engels). "
                    "Schrijft kanker.txt, niet_kanker.txt en pmids.tsv.")
    parser.add_argument("-o", "--output", type=Path, default=Path("."), metavar="MAP",
                        help="uitvoermap (standaard: huidige map)")
    parser.add_argument("-n", type=int, default=2000, metavar="N",
                        help="aantal documenten per klasse (standaard: %(default)s)")
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("-n moet minstens 1 zijn")

    aantallen = maak_corpus(args.output, args.n)
    print(", ".join(f"{k}: {v}" for k, v in aantallen.items()), "->", args.output, file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
