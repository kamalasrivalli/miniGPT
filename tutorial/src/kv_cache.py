import torch


class KVCache:
    def __init__(self):
        self.key = None
        self.value = None

    def update(self, key, value):
        if self.key is None:
            self.key = key
            self.value = value
        else:
            self.key = torch.cat(
                [self.key, key],
                dim=-2
            )

            self.value = torch.cat(
                [self.value, value],
                dim=-2
            )

        return self.key, self.value

    def clear(self):
        self.key = None
        self.value = None

if __name__ == "__main__":

    cache = KVCache()

    k1 = torch.randn(1, 4, 3, 16)
    v1 = torch.randn(1, 4, 3, 16)

    k, v = cache.update(k1, v1)

    print("After first update:", k.shape)

    k2 = torch.randn(1, 4, 1, 16)
    v2 = torch.randn(1, 4, 1, 16)

    k, v = cache.update(k2, v2)

    print("After second update:", k.shape)