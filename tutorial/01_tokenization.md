class BasicTokenizer:

    def __init__(self, text):
        tokens = text.split()

        self.vocab = {}
        for token in tokens:
            if token not in self.vocab:
                self.vocab[token] = len(self.vocab)

    def encode(self, text):
        tokens = text.split()
        return [self.vocab[token] for token in tokens]

    def decode(self, ids):
        reverse_vocab = {v: k for k, v in self.vocab.items()}
        return " ".join(reverse_vocab[i] for i in ids)


text = "I love NLP"

tokenizer = BasicTokenizer(text)

ids = tokenizer.encode(text)

print("Vocabulary:", tokenizer.vocab)
print("Token IDs:", ids)
print("Decoded:", tokenizer.decode(ids))

Start with small units → count frequent adjacent pairs → merge the most frequent pair → repeat → use learned merges to tokenize new text.