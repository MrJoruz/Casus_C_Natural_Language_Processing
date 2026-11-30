import re
import string
import collections
import pickle

class BPETokenizer:
    def __init__(self, lowercase=False, punctuation="keep", remove_special_char=True):
        self.lowercase = lowercase
        self.punctuation = punctuation
        self.remove_special_char = remove_special_char
        self.merges = []
        self.special_characters = list(string.punctuation)
        self.end_of_word = '/w'

    def __len__(self):
        return len(self.merges)

    def _prepare(self, text):
        """Bereidt de tekst voor o.b.v. de meegegeven params bij __init__"""
        if self.lowercase:
            text = text.lower()
        if self.punctuation == "strip":
            text = " ".join(c for c in text if c.isalnum())
        if self.remove_special_char:
            for i in self.special_characters:
                text = text.replace(i, "")

        text.split()
        return text

    @classmethod
    def load(cls, encoding):
        return read_tokens(encoding)


    def fit(self, corpus, max_tokens, min_freq):
        corpus = self._prepare(corpus)

        vocab = set()
        for doc in corpus:
            for char in doc:
                vocab.add(char)
        vocab = list(vocab)
        vocab.sort()

        vocab.append(self.end_of_word)

        word_splits = {}
        for doc in corpus:
            # Splits by " " char
            words = doc.split(' ')

            for word in words:
                char_list = list(word) + [self.end_of_word]

                word_tuple = tuple(char_list)

                if word_tuple not in word_splits:
                    word_splits[word_tuple] = 0
                word_splits[word_tuple] += 1

        # print(corpus[:100])
        # print(vocab)
        # top_25 = sorted(word_splits.items(), key=lambda x: x[1], reverse=True)[:25]
        # print('\n')
        # print(top_25)

        # --- helper functies

        def get_pair_stats(splits):
            pair_counts = collections.defaultdict(int)

            for world_tuple, freq in splits.items():
                symbols = list(world_tuple)

                for i in range(len(symbols)-1):
                    pair = (symbols[i], symbols[i+1])
                    pair_counts[pair] += freq

            return pair_counts

        # pair_counts_dict = get_pair_stats(word_splits)
        # top_25 = sorted(pair_counts_dict.items(), key=lambda x: x[1], reverse=True)[:25]
        # print(top_25)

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

        merges = {}
        current_splits = word_splits.copy()

        for i in range(max_tokens): # max_tokens is vocab_size in tokenize
            pair_stats = get_pair_stats(current_splits)

            if not pair_stats:
                break

            # Beste pair vinden
            best_pair = max(pair_stats, key=pair_stats.get)

            if pair_stats[best_pair] < min_freq: # min_freq in tokenize
                break

            # Merge van de beste pair in een nieuwe token
            current_splits = merge_pair(best_pair, current_splits)
            new_token = best_pair[0] + best_pair[1]

            vocab.append(new_token)

            merges[best_pair] = new_token

        self.merges = merges

    def encode(self, corpus):
        pass

    def save(self, output):
        with open(output, 'wb') as f:
            pickle.dump(self.merges, f)

def read_tokens(path):
    with open(path, 'rb') as f:
        dict = pickle.load(f)
    return dict


def write_tokens(param, tokens):
    return None