# Casus C Natural Language Processing

NLP-pijplijn voor de casus *Natural language Processing* (Modelleren van Kanker, bio-informatica, Hanzehogeschool Groningen). In vier lessen: tokenisatie met byte-pair encoding, bag-of-words classificatie, n-gram tekstgeneratie en CBOW-embeddings. De algoritmen zijn geïmplementeerd met alleen de standaardbibliotheken van python (excl embed gezien dat in de opdracht staat). In de notebooks gebruiken we vrij andere paketten.
 
## Repo-structuur

| Bestand                     | Les | Functie                                                                                                               |
|-----------------------------|-----|-----------------------------------------------------------------------------------------------------------------------|
| `nlp.py`                    | 1–4 | Gedeelde module: `BPETokenizer`, `NGramModel`, bag-of-words-functies, CBOW-training, lezen en schrijven van bestanden |
| `tokenize_bpe.py`           | 1   | BPE leren (`train`), tekst -> tokens (`encode`), tokens -> tekst (`decode`)                                           |
| `bagofwords.py`             | 2   | Documenten -> multi-hot / count / frequency / TF-IDF                                                  |
| `ngram.py`                  | 3   | n-gram model trainen op `.tok` en nieuwe tokens genereren                                                             |
| `embed.py`                  | 4   | CBOW-embedding trainen op `.tok`                                                                                      |
| `maak_corpus.py`            | 2   | PubMed-abstracts downloaden via de NCBI E-utilities                                                                   |
| `les1.ipynb` … `les4.ipynb` | 1–4 | Toepassing en interpretatie                                                                                           |
| `data/`                     |     | Invoerteksten                                                                                                         |
| `output/`                   |     | Gegenereerde `.enc`, `.tok`, `.bow`, `.emb` en teruggezette `.txt`                                                    |
| `run_all.sh`                |     | Maakt het mogelijk om de jupyter notebooks uit te voeren op assemblix                                                 |

Het tokenisatiescript heet `tokenize_bpe.py` en niet `tokenize.py`, omdat die naam botst met de standaardmodule `tokenize` van Python.

We raden je aan om tenminste les4.ipynb uit te voeren op assemblix, gezien de lange verwerkingstijd. Op assemblix met slurm duurt het +- 20 minuten, afhankelijk van de drukte natuurlijk.

## Installatie

Python 3.10 of nieuwer. Voor embed.py is het volgende nodig:

```bash
pip install scikit-learn scipy 
```

## Gebruik

Elk script toont met `-h` hulp. Uitvoer gaat standard naar `output/<soort>/`. `-v` toont voortgang, error berichten worden altijd getoond.

Voorbeeld:

```bash
# Les 1: encoding leren, tekst omzetten en terugzetten
python tokenize_bpe.py train data/les_1_nl.txt -n 1000            # -> output/encode/les_1_nl.enc
python tokenize_bpe.py encode data/les_1_en.txt -e output/encode/les_1_nl.enc
python tokenize_bpe.py decode output/tokenize/les_1_en.tok -e output/encode/les_1_nl.enc

# Les 2: bag-of-words van meerdere bestanden tegelijk
python bagofwords.py data/les_2_kanker.txt data/les_2_niet_kanker.txt -t tfidf -s output/encode/les_2.enc

# Les 3: 3-gram model, 200 tokens genereren
python ngram.py output/tokenize/les_3_bulkley.tok -n 3 -l 200 -s 1

# Les 4: embedding met window 2 en 50 neuronen
python embed.py output/tokenize/les_4_alles.tok -n 2 -H 50 -e output/encode/les_4_alles.enc
```

### Assemblix

Als je nog geen python omgeving hebt die hiervoor geschikt is, kan je het aanmaken op assemblix met de volgende terminal commando's

```bash
cd ~/Casus_C_Natural_Language_Processing
python3 --version # 3.10 of nieuwer is nodig
python3 -m venv ~/venvs/nlp
source ~/venvs/nlp/bin/activate
pip install --no-cache-dir numpy scipy scikit-learn matplotlib jupyter nbconvert ipykernel tokenizers nltk 
```

Als je zelf een environment hebt; verander in `run_all.sh` de 12e regel naar jouw venv.

Hoe je het via slurm runt:

```bash
mkdir -p logs # Heeft slurm nodig
sbatch run_all.sh # geeft "Sumbitted batch job <job_id>"
tail -f logs/nlp_12345.out # Meekijken, verander 12345 naar jouw <job_id>, ctrl-c stopt alleen het meekijken niet slurm
```

Als de job klaar is kan je in uitgevoerd/ zowel de jupyter-notebooks vinden met uitgevoerde cellen, als html paginas van de uitgevoerde notebooks.

## Bestandsformaten

| Extensie | Formaat                                                                                                                                         |
|----------|-------------------------------------------------------------------------------------------------------------------------------------------------|
| `.enc`   | Pickle met een dict: `lowercase`, `punctuation`, `end_of_word`, de georgende lijst `merges` en het `vocab` (de pos in de lijst is het token-ID) |
| `.tok`   | Platte tekst, een token-ID per regel                                                                                                            |
| `.bow`   | Platte tekst, een document per regel, getallen gescheiden door spaties; de pos is het token-ID                                                  |
| `.emb`   | Tab-gescheiden: token-ID, tekst van het token, vectorwaarden gescheiden door spatiues                                                           |

## Ontwerpkeuzes

- Tekst wordt eerst gesplitst in woorden en leestekens. Merges gebeuren nooit over woordgrenzen of leestekens heen. Het einde van een woord wordt gemarkeerd met `/w`.
- Tekens die niet in de trainingstekst voorkomen worden `<unk>`.

## Data

- Les 1: Wikipedia-pagina's [Kanker](https://nl.wikipedia.org/wiki/Kanker) en [Cancer](https://en.wikipedia.org/wiki/Cancer).
- Les 2: 2000 + 2000 PubMed-abstracts uit 2023 (onderzoeksartikelen, Engels), gemaakt met `maak_corpus.py`; PMID's in `data/les_2_pmids.tsv`.
- Les 3: L. D. Bulkley, *Cancer: Its Cause and Treatment*, Vol. I en II (Project Gutenberg [59550](https://www.gutenberg.org/ebooks/59550), [59312](https://www.gutenberg.org/ebooks/59312)).
- Les 4: de drie bovenstaande Engelse bronnen samen.

## Auteurs

Nicole Femke Bovenga - n.f.bovenga@st.hanze.nl <br>
Joris Deelstra - j.deelstra.2@st.hanze.nl