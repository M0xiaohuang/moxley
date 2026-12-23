"""Base Tokenizer state, vocabulary bookkeeping and save/load utilities."""

from __future__ import annotations

import json
import os
import unicodedata
from collections.abc import Mapping


def get_stats(ids, counts=None):
    """Count consecutive token pairs, optionally adding to an existing dict."""
    counts = {} if counts is None else counts
    for pair in zip(ids, ids[1:]):
        counts[pair] = counts.get(pair, 0) + 1
    return counts


def merge(ids, pair, idx):
    """Replace all non-overlapping, left-to-right occurrences of pair."""
    newids = []
    i = 0
    while i < len(ids):
        if ids[i] == pair[0] and i < len(ids) - 1 and ids[i + 1] == pair[1]:
            newids.append(idx)
            i += 2
        else:
            newids.append(ids[i])
            i += 1
    return newids


def replace_control_characters(s: str) -> str:
    chars = []
    for ch in s:
        if unicodedata.category(ch)[0] != "C":
            chars.append(ch)
        else:
            chars.append(f"\\u{ord(ch):04x}")
    return "".join(chars)


def render_token(t: bytes) -> str:
    s = t.decode("utf-8", errors="replace")
    return replace_control_characters(s)


class Tokenizer:
    """Base class with vocabulary construction and serialization support."""

    def __init__(self):
        self.merges = {}  # (int, int) -> int
        self.pattern = ""
        self.special_tokens = {}  # str -> int
        self.inverse_special_tokens = {}  # int -> str
        self.vocab = self._build_vocab()  # int -> bytes

    def train(self, text, vocab_size, verbose=False):
        raise NotImplementedError

    def encode(self, text):
        raise NotImplementedError

    def decode(self, ids):
        raise NotImplementedError

    @staticmethod
    def _validate_special_tokens(special_tokens, merges):
        if not isinstance(special_tokens, Mapping):
            raise TypeError("special_tokens must be a mapping of str to int")
        result = {}
        used = set(range(256)) | set(merges.values())
        for token, idx in special_tokens.items():
            if not isinstance(token, str) or not token:
                raise ValueError("special token strings must be non-empty str values")
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 0:
                raise ValueError(f"invalid special token id for {token!r}: {idx!r}")
            if idx in used:
                raise ValueError(f"token id {idx} is already in use")
            used.add(idx)
            result[token] = idx
        return result

    @staticmethod
    def _make_vocab(merges, special_tokens):
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for (p0, p1), idx in merges.items():
            if not isinstance(idx, int) or isinstance(idx, bool) or idx < 256:
                raise ValueError(f"invalid merge token id: {idx!r}")
            if idx in vocab:
                raise ValueError(f"duplicate token id: {idx}")
            if p0 not in vocab or p1 not in vocab:
                raise ValueError(f"merge parents for token {idx} must come first")
            vocab[idx] = vocab[p0] + vocab[p1]
        for token, idx in special_tokens.items():
            if idx in vocab:
                raise ValueError(f"token id {idx} is already in use")
            if not isinstance(token, str) or not token:
                raise ValueError("special token strings must be non-empty str values")
            vocab[idx] = token.encode("utf-8")
        return vocab

    def _build_vocab(self):
        return self._make_vocab(self.merges, self.special_tokens)

    def _after_state_change(self):
        """Hook for subclasses after training/loading/registering tokens."""

    def register_special_tokens(self, special_tokens):
        special_tokens = self._validate_special_tokens(special_tokens, self.merges)
        self.special_tokens = special_tokens
        self.inverse_special_tokens = {idx: token for token, idx in special_tokens.items()}
        self.vocab = self._make_vocab(self.merges, self.special_tokens)
        self._after_state_change()

    def _write_vocab(self, vocab_file, vocab):
        inverted_merges = {idx: pair for pair, idx in self.merges.items()}
        with open(os.fspath(vocab_file), "w", encoding="utf-8", newline="\n") as f:
            for idx in sorted(vocab):
                token = vocab[idx]
                rendered = render_token(token)
                if idx in inverted_merges:
                    idx0, idx1 = inverted_merges[idx]
                    s0 = render_token(vocab[idx0])
                    s1 = render_token(vocab[idx1])
                    f.write(f"[{s0}][{s1}] -> [{rendered}] {idx}\n")
                else:
                    f.write(f"[{rendered}] {idx}\n")

    def save_vocab(self, vocab_file):
        self._write_vocab(vocab_file, self.vocab)

    def save(self, file_prefix):
        """Write a lossless ``.model`` file and a readable ``.vocab`` file."""
        prefix = os.fspath(file_prefix)
        legacy_safe = (
            "\n" not in self.pattern
            and "\r" not in self.pattern
            and self.pattern == self.pattern.strip()
            and all(not any(ch.isspace() for ch in token) for token in self.special_tokens)
        )

        with open(prefix + ".model", "w", encoding="utf-8", newline="\n") as f:
            if legacy_safe:
                # Keep compatibility with files produced by minbpe.
                f.write("minbpe v1\n")
                f.write(f"{self.pattern}\n")
                f.write(f"{len(self.special_tokens)}\n")
                for special, idx in self.special_tokens.items():
                    f.write(f"{special} {idx}\n")
                for p0, p1 in self.merges:
                    f.write(f"{p0} {p1}\n")
            else:
                payload = {
                    "pattern": self.pattern,
                    "special_tokens": [[token, idx] for token, idx in self.special_tokens.items()],
                    "merges": [[p0, p1, idx] for (p0, p1), idx in self.merges.items()],
                }
                f.write("mxhbbpe v1\n")
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

        self.save_vocab(prefix + ".vocab")

    def load(self, model_file):
        """Load a model written by :meth:`save` (also accepts minbpe v1 files)."""
        model_file = os.fspath(model_file)
        if not model_file.endswith(".model"):
            raise ValueError("model_file must end with .model")

        with open(model_file, "r", encoding="utf-8", newline="") as f:
            version = f.readline().rstrip("\r\n")
            if version == "minbpe v1":
                pattern = f.readline().rstrip("\r\n")
                num_special = int(f.readline().strip())
                specials = {}
                for _ in range(num_special):
                    line = f.readline().rstrip("\r\n")
                    token, raw_idx = line.rsplit(None, 1)
                    specials[token] = int(raw_idx)
                merges = {}
                idx = 256
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    p0, p1 = map(int, line.split())
                    merges[(p0, p1)] = idx
                    idx += 1
            elif version == "mxhbbpe v1":
                payload = json.loads(f.readline())
                pattern = payload["pattern"]
                specials = {token: int(idx) for token, idx in payload["special_tokens"]}
                merges = {}
                for p0, p1, idx in payload["merges"]:
                    merges[(int(p0), int(p1))] = int(idx)
            else:
                raise ValueError(f"unsupported model version: {version!r}")

        if not isinstance(pattern, str):
            raise ValueError("model pattern must be a string")
        specials = self._validate_special_tokens(specials, merges)
        vocab = self._make_vocab(merges, specials)

        self.pattern = pattern
        self.merges = merges
        self.special_tokens = specials
        self.inverse_special_tokens = {idx: token for token, idx in specials.items()}
        self.vocab = vocab
        self._after_state_change()
