"""Tiktoken interoperability and the GPT-4 tokenizer wrapper."""

from __future__ import annotations

import json
import os

from .regex import GPT4_SPLIT_PATTERN, RegexTokenizer


GPT4_SPECIAL_TOKENS = {
    "<|endoftext|>": 100257,
    "<|fim_prefix|>": 100258,
    "<|fim_middle|>": 100259,
    "<|fim_suffix|>": 100260,
    "<|endofprompt|>": 100276,
}


def bpe(mergeable_ranks, token, max_rank):
    """Reconstruct the two children of one tiktoken mergeable token."""
    parts = [bytes([b]) for b in token]
    while True:
        min_idx = None
        min_rank = None
        for i, pair in enumerate(zip(parts[:-1], parts[1:])):
            rank = mergeable_ranks.get(pair[0] + pair[1])
            if rank is not None and (min_rank is None or rank < min_rank):
                min_idx = i
                min_rank = rank
        if min_rank is None or (max_rank is not None and min_rank >= max_rank):
            break
        parts = parts[:min_idx] + [parts[min_idx] + parts[min_idx + 1]] + parts[min_idx + 2:]
    return parts


_bpe_token_parts = bpe


def recover_merges(mergeable_ranks):
    """Recover minbpe-style merge pairs from tiktoken's mergeable ranks."""
    merges = {}
    for token, rank in mergeable_ranks.items():
        if len(token) == 1:
            continue
        pair = tuple(bpe(mergeable_ranks, token, max_rank=rank))
        if len(pair) != 2:
            raise ValueError(f"cannot recover a pair for token {token!r}")
        merges[(mergeable_ranks[pair[0]], mergeable_ranks[pair[1]])] = rank
    return merges


class TiktokenTokenizer(RegexTokenizer):
    """Exact in-memory wrapper for an installed ``tiktoken`` encoding.

    Supports the historical byte permutation and special tokens, and can be
    saved and loaded without requiring the original tiktoken package.
    """

    def __init__(self, encoding_name="cl100k_base", *, pattern=None, special_tokens=None):
        try:
            import tiktoken
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("TiktokenTokenizer requires the tiktoken package") from exc

        encoding = tiktoken.get_encoding(encoding_name)
        self.encoding_name = encoding_name
        split_pattern = encoding._pat_str if pattern is None else pattern
        super().__init__(pattern=split_pattern)

        mergeable_ranks = encoding._mergeable_ranks
        self.merges = recover_merges(mergeable_ranks)
        self.vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            self.vocab[idx] = self.vocab[p0] + self.vocab[p1]
        self.byte_shuffle = {i: int(mergeable_ranks[bytes([i])]) for i in range(256)}
        self.inverse_byte_shuffle = {v: k for k, v in self.byte_shuffle.items()}
        chosen_specials = encoding._special_tokens if special_tokens is None else special_tokens
        self.register_special_tokens(chosen_specials)

    def train(self, text, vocab_size, verbose=False):
        raise NotImplementedError("TiktokenTokenizer is pretrained and cannot be trained")

    def _encode_chunk(self, text_bytes):
        shuffled = bytes(self.byte_shuffle[b] for b in text_bytes)
        return super()._encode_chunk(shuffled)

    def decode(self, ids):
        parts = []
        for idx in ids:
            if idx in self.inverse_special_tokens:
                parts.append(self.inverse_special_tokens[idx].encode("utf-8"))
                continue
            token = self.vocab.get(idx)
            if token is None:
                raise ValueError(f"invalid token id: {idx}")
            try:
                parts.append(bytes(self.inverse_byte_shuffle[b] for b in token))
            except KeyError as exc:
                raise ValueError(f"invalid token id: {idx}") from exc
        return b"".join(parts).decode("utf-8", errors="replace")

    def save_vocab(self, vocab_file):
        vocab = {idx: bytes([self.inverse_byte_shuffle[idx]]) for idx in range(256)}
        for (p0, p1), idx in self.merges.items():
            vocab[idx] = vocab[p0] + vocab[p1]
        for token, idx in self.special_tokens.items():
            vocab[idx] = token.encode("utf-8")
        self._write_vocab(vocab_file, vocab)

    def save(self, file_prefix):
        prefix = os.fspath(file_prefix)
        payload = {
            "encoding_name": self.encoding_name,
            "pattern": self.pattern,
            "special_tokens": [[token, idx] for token, idx in self.special_tokens.items()],
            "merges": [[p0, p1, idx] for (p0, p1), idx in self.merges.items()],
            "byte_shuffle": [self.byte_shuffle[i] for i in range(256)],
        }
        with open(prefix + ".model", "w", encoding="utf-8", newline="\n") as f:
            f.write("mxhbbpe-tiktoken v1\n")
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        self.save_vocab(prefix + ".vocab")

    def load(self, model_file):
        model_file = os.fspath(model_file)
        if not model_file.endswith(".model"):
            raise ValueError("model_file must end with .model")
        with open(model_file, "r", encoding="utf-8", newline="") as f:
            if f.readline().rstrip("\r\n") != "mxhbbpe-tiktoken v1":
                raise ValueError("not a saved TiktokenTokenizer model")
            payload = json.loads(f.readline())

        shuffle_values = [int(x) for x in payload["byte_shuffle"]]
        if len(shuffle_values) != 256 or set(shuffle_values) != set(range(256)):
            raise ValueError("byte_shuffle must be a permutation of 256 byte values")
        shuffle = dict(enumerate(shuffle_values))
        inverse = {v: k for k, v in shuffle.items()}
        specials = {token: int(idx) for token, idx in payload["special_tokens"]}
        specials = self._validate_special_tokens(specials, {
            (int(p0), int(p1)): int(idx) for p0, p1, idx in payload["merges"]
        })
        merges = {(int(p0), int(p1)): int(idx) for p0, p1, idx in payload["merges"]}
        vocab = self._make_vocab(merges, specials)

        self.encoding_name = payload.get("encoding_name", "custom")
        self.pattern = payload["pattern"]
        self.merges = merges
        self.special_tokens = specials
        self.inverse_special_tokens = {idx: token for token, idx in specials.items()}
        self.byte_shuffle = shuffle
        self.inverse_byte_shuffle = inverse
        self.vocab = vocab
        self._after_state_change()


class GPT4Tokenizer(TiktokenTokenizer):
    """cl100k_base with minbpe's GPT-4 split pattern and special tokens."""

    def __init__(self):
        super().__init__(
            "cl100k_base",
            pattern=GPT4_SPLIT_PATTERN,
            special_tokens=GPT4_SPECIAL_TOKENS,
        )


# The more general name for the tiktoken wrapper.
GPTTokenizer = TiktokenTokenizer

__all__ = [
    "TiktokenTokenizer",
    "GPTTokenizer",
    "GPT4Tokenizer",
    "GPT4_SPECIAL_TOKENS",
    "recover_merges",
]
