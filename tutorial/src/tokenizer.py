from collections import Counter
import json


class BPETokenizer:
    def __init__(self, text, vocab_size=1000):
        self.vocab_size = vocab_size

        # Start with bytes
        self.tokens = list(text.encode("utf-8"))

        self.vocab = set(self.tokens)
        self.merges = {}

        self._train()

    def _get_stats(self, tokens):
        return Counter(zip(tokens, tokens[1:]))

    def _merge(self, tokens, pair, new_token):
        result = []
        i = 0

        while i < len(tokens):
            if (
                i < len(tokens) - 1
                and (tokens[i], tokens[i + 1]) == pair
            ):
                result.append(new_token)
                i += 2
            else:
                result.append(tokens[i])
                i += 1

        return result

    def _train(self):
        next_token = 256

        while len(self.vocab) < self.vocab_size:
            stats = self._get_stats(self.tokens)

            if not stats:
                break

            best_pair, _ = stats.most_common(1)[0]

            self.tokens = self._merge(
                self.tokens,
                best_pair,
                next_token
            )

            self.merges[best_pair] = next_token
            self.vocab.add(next_token)

            next_token += 1

    def encode(self, text):
        tokens = list(text.encode("utf-8"))

        while True:
            pairs = list(zip(tokens, tokens[1:]))

            applicable = [
                pair for pair in pairs
                if pair in self.merges
            ]

            if not applicable:
                break

            pair = min(
                applicable,
                key=lambda p: self.merges[p]
            )

            tokens = self._merge(
                tokens,
                pair,
                self.merges[pair]
            )

        return tokens

    def decode(self, tokens):
        reverse_merges = {
            value: key
            for key, value in self.merges.items()
        }

        while any(token >= 256 for token in tokens):
            result = []

            for token in tokens:
                if token in reverse_merges:
                    result.extend(reverse_merges[token])
                else:
                    result.append(token)

            tokens = result

        return bytes(tokens).decode("utf-8", errors="replace")

    def save(self, path):
        data = {
            "vocab_size": self.vocab_size,
            "merges": [
                [list(pair), token]
                for pair, token in self.merges.items()
            ]
        }

        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        tokenizer = cls.__new__(cls)

        tokenizer.vocab_size = data["vocab_size"]

        tokenizer.merges = {
            tuple(pair): token
            for pair, token in data["merges"]
        }

        tokenizer.vocab = set(range(tokenizer.vocab_size))

        return tokenizer


if __name__ == "__main__":

    with open("data/input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    # Train tokenizer
    tokenizer = BPETokenizer(
        text,
        vocab_size=500
    )

    # Save tokenizer
    tokenizer.save("tokenizer.json")

    # Load tokenizer
    tokenizer = BPETokenizer.load(
        "tokenizer.json"
    )

    sample = "To be, or not to be."

    encoded = tokenizer.encode(sample)
    decoded = tokenizer.decode(encoded)

    print("Encoded:", encoded)
    print("Decoded:", decoded)