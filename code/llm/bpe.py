"""Byte-level BPE tokenizer in the style of GPT-2 (training, encoding, decoding).

Text is first split into chunks with GPT-2's regex (so merges never cross a
word / number / punctuation boundary), each chunk is turned into UTF-8 bytes,
and the most frequent adjacent pair is merged repeatedly.
"""
from collections import Counter

import regex as re

GPT2_PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""


def merge(ids, pair, new_id):
    """Replace every occurrence of `pair` in the tuple `ids` with `new_id`."""
    out, i = [], 0
    while i < len(ids):
        if i < len(ids) - 1 and ids[i] == pair[0] and ids[i + 1] == pair[1]:
            out.append(new_id)
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return tuple(out)


class BPE:
    def __init__(self):
        self.merges = {}                                   # (a, b) -> new id, in merge order
        self.vocab = {i: bytes([i]) for i in range(256)}   # id -> bytes

    def train(self, text, vocab_size, verbose=False):
        words = Counter(tuple(c.encode("utf-8")) for c in re.findall(GPT2_PAT, text))
        for new_id in range(256, vocab_size):
            stats = Counter()
            for w, n in words.items():
                for p in zip(w, w[1:]):
                    stats[p] += n
            if not stats:
                break
            pair = max(stats, key=stats.get)               # the most frequent pair
            self.merges[pair] = new_id
            self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
            words = Counter({merge(w, pair, new_id): n for w, n in words.items()})
            if verbose and new_id < 256 + 20:
                print(new_id, pair, self.vocab[new_id], stats[pair])
        return self

    def _encode_chunk(self, ids):
        while len(ids) >= 2:
            # merge the pair that was learned earliest (lowest new id) first
            pair = min(zip(ids, ids[1:]), key=lambda p: self.merges.get(p, float("inf")))
            if pair not in self.merges:
                break
            ids = merge(ids, pair, self.merges[pair])
        return list(ids)

    def encode(self, text):
        cache, out = {}, []
        for c in re.findall(GPT2_PAT, text):
            if c not in cache:
                cache[c] = self._encode_chunk(tuple(c.encode("utf-8")))
            out.extend(cache[c])
        return out

    def decode(self, ids):
        return b"".join(self.vocab[i] for i in ids).decode("utf-8", errors="replace")


if __name__ == "__main__":
    tok = BPE().train("low lower lowest newer newest wider " * 50, 256 + 10, verbose=True)
    ids = tok.encode("lowest newest")
    print(ids, [tok.vocab[i] for i in ids], tok.decode(ids))
