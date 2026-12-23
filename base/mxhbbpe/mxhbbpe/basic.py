"""Byte-level BPE tokenizer without regex pre-tokenization."""

from __future__ import annotations

import regex as re

from .base import Tokenizer, merge


class BasicTokenizer(Tokenizer):
    """Train byte-level BPE over the whole text as one stream."""

    _ENCODE_CACHE_LIMIT = 8192

    def __init__(self, special_tokens=None):
        super().__init__()
        self.pattern = ""
        self.use_regex = False
        self._encode_cache = {}
        self._special_regex_cache = {}
        if special_tokens is not None:
            self.register_special_tokens(special_tokens)

    def _after_state_change(self):
        self._encode_cache = {}
        self._special_regex_cache = {}

    def _training_chunks(self, text):
        """Return byte chunks to count while training."""
        return [text.encode("utf-8")] if text else []

    def train(self, text, vocab_size, verbose=False):
        """Learn ``vocab_size - 256`` merges from UTF-8 bytes."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        if not isinstance(vocab_size, int) or isinstance(vocab_size, bool):
            raise TypeError("vocab_size must be an integer")
        if vocab_size < 256:
            raise ValueError("vocab_size must be at least 256")

        frequencies = {}
        for raw in self._training_chunks(text):
            if raw:
                frequencies[raw] = frequencies.get(raw, 0) + 1
        seqs = [[list(raw), count] for raw, count in frequencies.items()]

        num_merges = vocab_size - 256
        merges = {}
        vocab = {idx: bytes([idx]) for idx in range(256)}
        for i in range(num_merges):
            stats = {}
            for ids, count in seqs:
                for pair in zip(ids, ids[1:]):
                    stats[pair] = stats.get(pair, 0) + count
            if not stats:
                break
            pair = max(stats, key=stats.get)
            idx = 256 + i
            for item in seqs:
                item[0] = merge(item[0], pair, idx)
            merges[pair] = idx
            vocab[idx] = vocab[pair[0]] + vocab[pair[1]]
            if verbose:
                print(
                    f"merge {i + 1}/{num_merges}: {pair} -> {idx} "
                    f"({vocab[idx]}) had {stats[pair]} occurrences"
                )

        self.merges = merges
        self.vocab = self._make_vocab(merges, self.special_tokens)
        self._after_state_change()

    def decode(self, ids):
        parts = []
        for idx in ids:
            if idx in self.vocab:
                parts.append(self.vocab[idx])
            elif idx in self.inverse_special_tokens:
                parts.append(self.inverse_special_tokens[idx].encode("utf-8"))
            else:
                raise ValueError(f"invalid token id: {idx}")
        return b"".join(parts).decode("utf-8", errors="replace")

    def _encode_chunk(self, text_bytes):
        if not isinstance(text_bytes, (bytes, bytearray, memoryview)):
            raise TypeError("text_bytes must be bytes-like")
        text_bytes = bytes(text_bytes)
        if not text_bytes:
            return []
        cached = self._encode_cache.get(text_bytes)
        if cached is not None:
            return list(cached)

        ids = list(text_bytes)
        ranks = self.merges
        while len(ids) >= 2:
            stats = {}
            for pair in zip(ids, ids[1:]):
                stats[pair] = stats.get(pair, 0) + 1
            pair = min(stats, key=lambda p: ranks.get(p, float("inf")))
            if pair not in ranks:
                break
            ids = merge(ids, pair, ranks[pair])

        if len(self._encode_cache) >= self._ENCODE_CACHE_LIMIT:
            self._encode_cache.clear()
        self._encode_cache[text_bytes] = tuple(ids)
        return ids

    def encode_ordinary(self, text):
        """Encode text, treating registered special-token strings literally."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        return self._encode_chunk(text.encode("utf-8"))

    def _resolve_allowed_special(self, text, allowed_special):
        if allowed_special == "all":
            return dict(self.special_tokens)
        if allowed_special == "none":
            return {}
        if allowed_special == "none_raise":
            for token in self.special_tokens:
                if token in text:
                    raise ValueError(f"text contains disallowed special token {token!r}")
            return {}
        if isinstance(allowed_special, (set, frozenset, list, tuple)):
            special = {}
            for token in allowed_special:
                if token not in self.special_tokens:
                    raise ValueError(f"unknown special token: {token!r}")
                special[token] = self.special_tokens[token]
            return special
        raise ValueError(f"allowed_special={allowed_special!r} not understood")

    def _special_pattern(self, special):
        key = tuple(sorted(special, key=len, reverse=True))
        pattern = self._special_regex_cache.get(key)
        if pattern is None:
            pattern = re.compile("|".join(re.escape(token) for token in key))
            self._special_regex_cache[key] = pattern
        return pattern

    def encode(self, text, allowed_special="none_raise"):
        """Encode text, safely opting in to special-token recognition."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        special = self._resolve_allowed_special(text, allowed_special)
        if not special:
            return self.encode_ordinary(text)

        ids = []
        pos = 0
        for match in self._special_pattern(special).finditer(text):
            if match.start() > pos:
                ids.extend(self.encode_ordinary(text[pos : match.start()]))
            ids.append(special[match.group(0)])
            pos = match.end()
        if pos < len(text):
            ids.extend(self.encode_ordinary(text[pos:]))
        return ids
