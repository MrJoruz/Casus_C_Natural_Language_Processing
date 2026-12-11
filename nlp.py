import random
import re
import string
import collections
import pickle
import math

class BPETokenizer:
    def __init__(self, lowercase=False, punctuation="keep", remove_special_char=True):
        self.lowercase = lowercase
        self.punctuation = punctuation
        self.remove_special_char = remove_special_char
        self.merges = []
        self.special_characters = list(string.punctuation)
        self.end_of_word = '/w'
        self.unknown = "<unk>" # Token voor tekens die niet in de trainingstekst voorkomen

    def __len__(self):
        return len(self.vocab)

    def _prepare(self, text):
        """Bereidt de tekst voor o.b.v. de meegegeven params bij __init__"""
        if self.lowercase:
            text = text.lower()
        if self.punctuation == "strip":
            text = re.sub(r"[^\w\s]", " ", text)
            return text.split()
        # "keep": elk leesteken wordt een eigen 'woord', zodat het nooit met letters samengevoegd wordt
        return re.findall(r"\w+|[^\w\s]", text)

    @classmethod
    def load(cls, path):
        with open(path, "rb") as f:
            data = pickle.load(f)
        tok = cls(lowercase=data["lowercase"], punctuation=data["punctuation"])
        tok.end_of_word = data["end_of_word"]
        tok.merges = data["merges"]
        tok.vocab = data["vocab"]
        return tok


    def fit(self, corpus, max_tokens, min_freq):
        corpus = self._prepare(corpus)

        # Het unknown-token staat vanaf het begin in het vocabulaire, zodat het een vast
        # nummer krijgt. Het telt mee voor max_tokens, net als de losse tekens en '/w'.
        vocab = sorted({c for w in corpus for c in w}) + [self.end_of_word, self.unknown]
        word_splits = collections.Counter(tuple(w) + (self.end_of_word,) for w in corpus)

        # --- helper functies

        def get_pair_stats(splits):
            pair_counts = collections.defaultdict(int)

            for world_tuple, freq in splits.items():
                symbols = list(world_tuple)

                for i in range(len(symbols)-1):
                    pair = (symbols[i], symbols[i+1])
                    pair_counts[pair] += freq

            return pair_counts

        def merge_pair(pair_to_merge, splits):
            new_splits = {}
            (first_char, second_char) = pair_to_merge
            merged_token = first_char + second_char


            for word_tuple, freq in splits.items():
                symbols = list(word_tuple)
                new_symbols = []

                i=0
                while i < len(symbols):
                    if i < len(symbols) - 1 and symbols[i] == first_char and symbols[i+1] == second_char:
                        new_symbols.append(merged_token)
                        i+=2 # Skip naar het volgende symbool

                    else:
                        new_symbols.append(symbols[i])
                        i += 1

                new_splits[tuple(new_symbols)] = freq
            return new_splits

        # --- BPE merging loop

        merges = []
        current_splits = dict(word_splits)
        for _ in range(max_tokens - len(vocab)): # Max tokens is vocab_size in tokenize_bpe.py
            pair_stats = get_pair_stats(current_splits)
            if not pair_stats:
                break

            best_pair = max(pair_stats, key=pair_stats.get)
            if pair_stats[best_pair] < min_freq:
                break

            current_splits = merge_pair(best_pair, current_splits)
            vocab.append(best_pair[0] + best_pair[1])
            merges.append(best_pair)

        self.merges = merges  # een lijst, de volgorde is nodig bij encode
        self.vocab = vocab

    def encode(self, corpus):
        corpus = self._prepare(corpus)

        # Maakt een opzoektabel. Hoe eerder de merge is geleerd hoe eerder ie moet worden samengevoegd
        rang_van_paar = {}
        for pos in range(len(self.merges)):
            paar = self.merges[pos]
            rang_van_paar[paar] = pos

        alle_tokens = []

        for woord in corpus:
            symbolen = list(woord)
            symbolen.append(self.end_of_word)

            while True:
                beste_rang = None
                beste_index = None

                for i in range(len(symbolen) - 1):
                    paar = (symbolen[i], symbolen[i+1])

                    if paar in rang_van_paar:
                        rang = rang_van_paar[paar]

                        if beste_rang is None or rang < beste_rang:
                            beste_rang = rang
                            beste_index = i

                # Geen enkel bekend paar gevonden
                if beste_index is None:
                    break # Klaar met dit woord

                # Voeg het gevonden paar samen tot symbool
                nieuwe_symbolen = []
                i = 0
                while i < len(symbolen):
                    if i == beste_index:
                        samengevoegd = symbolen[i] + symbolen[i + 1]
                        nieuwe_symbolen.append(samengevoegd)
                        i += 2  # sla het tweede deel van het paar over
                    else:
                        nieuwe_symbolen.append(symbolen[i])
                        i += 1

                symbolen = nieuwe_symbolen

            # Voeg de tokens van dit woord toe aan het totaal
            for symbool in symbolen:
                alle_tokens.append(symbool)

        # De casus vraagt tokens als getallen.

        # Het nummer van een token is zijn positie in self.vocab. Een teken dat niet in de trainingstekst stond, staat niet in het
        # vocabulaire en krijgt daarom het nummer van het unknown-token.
        token_naar_id = {token: i for i, token in enumerate(self.vocab)}
        onbekend_id = token_naar_id[self.unknown]
        return [token_naar_id.get(token, onbekend_id) for token in alle_tokens]

    def decode(self, tokens):
        """Zet een lijst token-ID's terug om in tekst.

        Elk ID is de positie van het token in self.vocab. De tokens worden aan elkaar
        geplakt en elke einde-woord-markering wordt een spatie. De tekst is niet precies
        gelijk aan het origineel, omdat _prepare regeleinden weggooit en leestekens als
        losse woorden behandelt. Daardoor komt er een spatie voor elk leesteken.
        """
        # int() is nodig omdat read_tokens elke regel als string inleest
        stukjes = [self.vocab[int(token)] for token in tokens]
        tekst = "".join(stukjes)
        return tekst.replace(self.end_of_word, " ").strip()

    def save(self, output):
        data = {
            "lowercase": self.lowercase,
            "punctuation": self.punctuation,
            "end_of_word": self.end_of_word,
            "merges": self.merges,
            "vocab": self.vocab,
        }
        with open(output, "wb") as f:
            pickle.dump(data, f)

def read_tokens(path):
    tokens = []
    with open(path, "r", encoding='utf-8') as f:
        for regel in f:
            token = regel.rstrip('\n')
            tokens.append(token)
        return tokens

def write_tokens(path, tokens):
    with open(path, 'w', encoding='utf-8') as f:
        for token in tokens:
            # Tokens zijn nu getallen en write() accepteert alleen tekst
            f.write(str(token) + '\n')

## ngram deel
class NGramModel:

    def __init__(self, n=3):
        self.n = n
        self.counts = {}

    def fit(self, tokens):
        # Sliding door de tokens
        for i in range(len(tokens)):
            token = tokens[i]

            # Ook de kortere contexten tellen (n-1 tot en met 0 tokens), die zijn nodig voor backoff
            for k in range(self.n):
                if i - k < 0:
                    break  # aan het begin zijn er nog geen k tokens voor dit token
                context = tuple(tokens[i - k:i])

                # Bijhouden hoe vaak token na deze context komt
                if context not in self.counts:
                    self.counts[context] = {}
                self.counts[context][token] = self.counts[context].get(token, 0) + 1

    def next_token(self, previous_tokens):
        # begint met de laatste n-1 tokens. Is die context nooit gezien, probeer dan een token minder.
        # Bij 0 tokens context is er altijd een antwoord (gewoon hoe vaak elk token voorkomt).
        for k in range(self.n - 1, -1, -1):
            context = tuple(previous_tokens[len(previous_tokens) - k:])  # de laatste k tokens
            if context in self.counts:
                followers = self.counts[context]
                total = sum(followers.values())

                # Kans per token is telling(context + token) / telling(context)
                probabilities = [count / total for count in followers.values()]
                return random.choices(list(followers), weights=probabilities)[0]

    def sample(self, length):
        # Een context van n-1 tokens die in de trainingsdata voorkwam
        starts = [context for context in self.counts if len(context) == self.n - 1]
        output = list(random.choice(starts))

        # Steeds een nieuw token trekken op basis van de vorige tokens
        while len(output) < length:
            output.append(self.next_token(output))
        return output[:length]  # het begin kan langer zijn dan length als length < n-1


## bag-of-words deel
def multihot(document, vocab_size):
    aanwezig = set(document)  # set zoekt sneller op dan een lijst
    return [1 if token in aanwezig else 0 for token in range(vocab_size)]


def count(document, vocab_size):
    telling = collections.Counter(document)
    return [telling[token] for token in range(vocab_size)]


def frequency(document, vocab_size):
    return [aantal / len(document) for aantal in count(document, vocab_size)]


def tf_idf(documenten, vocab_size):
    N = len(documenten)

    # In hoeveel documenten elk token voorkomt, set() telt een token maar één keer per document
    df = collections.Counter()
    for document in documenten:
        df.update(set(document))

    idf = [math.log(N / df[token]) if df[token] else 0 for token in range(vocab_size)]  # 0 als het token nergens voorkomt

    vectoren = []
    for document in documenten:
        tf = frequency(document, vocab_size)
        vectoren.append([tf[token] * idf[token] for token in range(vocab_size)])
    return vectoren


## embedding deel
def cbow_data(tokens, n, vocab_size):
    from scipy.sparse import lil_matrix  # sparse matrix, want bijna alle waarden zijn 0 en dat scheelt veel geheugen

    X = lil_matrix((len(tokens) - 2 * n, vocab_size))
    y = []
    # Invoer is de multi-hot van n tokens links en rechts, uitvoer is het middelste token
    for i in range(n, len(tokens) - n):
        for token in tokens[i - n:i] + tokens[i + 1:i + n + 1]:
            X[i - n, token] = 1
        y.append(tokens[i])
    return X.tocsr(), y


def train_embeddings(tokens, n=2, hidden=50, max_iter=200, seed=None):
    from sklearn.neural_network import MLPClassifier  # hier importeren, anders laden tokenize en ngram ook sklearn

    vocab_size = max(tokens) + 1
    X, y = cbow_data(tokens, n, vocab_size)

    # (hidden,) is één verborgen laag, identity maakt die lineair zoals bij word2vec
    model = MLPClassifier(hidden_layer_sizes=(hidden,), activation="identity",
                          max_iter=max_iter, random_state=seed)
    model.fit(X, y)

    # coefs_[1] zijn de gewichten van verborgen laag naar uitvoer, elke kolom is de embedding van één token
    uitvoer_gewichten = model.coefs_[1]
    return {token: uitvoer_gewichten[:, kolom] for kolom, token in enumerate(model.classes_)}


def write_embeddings(path, embeddings, tokenizer=None):
    # Per regel token-ID, tekst van het token en de vector, gescheiden door tabs
    with open(path, "w", encoding="utf-8") as f:
        for token, vector in sorted(embeddings.items()):
            tekst = tokenizer.vocab[token] if tokenizer else ""
            getallen = " ".join(f"{waarde:.5f}" for waarde in vector)
            f.write(f"{token}\t{tekst}\t{getallen}\n")


def read_embeddings(path):
    embeddings = {}
    with open(path, encoding="utf-8") as f:
        for regel in f:
            token, tekst, getallen = regel.rstrip("\n").split("\t")
            embeddings[int(token)] = (tekst, [float(g) for g in getallen.split()])
    return embeddings