"""Byte-level BPE with GPT-2/GPT-4 regex pre-tokenization."""

from __future__ import annotations

import regex as re

from .basic import BasicTokenizer


GPT2_SPLIT_PATTERN = (
    r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
)
GPT4_SPLIT_PATTERN = (
    r"""'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}+|\p{N}{1,3}|"""
    r""" ?[^\s\p{L}\p{N}]++[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+"""
)


class RegexTokenizer(BasicTokenizer):
    """Trainable byte-level BPE with regex pre-tokenization.

    ``pattern=None`` selects :data:`GPT4_SPLIT_PATTERN`. Pattern matches define
    pre-tokenization chunks; any text not matched by a custom pattern is still
    retained as a chunk, so encoding is always lossless.
    """

    def __init__(self, pattern=None, special_tokens=None):
        super().__init__()
        self.use_regex = True
        self.pattern = GPT4_SPLIT_PATTERN if pattern is None else pattern
        self._compile_pattern()
        if special_tokens is not None:
            self.register_special_tokens(special_tokens)

    def _compile_pattern(self):
        if isinstance(self.pattern, str):
            self.compiled_pattern = re.compile(self.pattern)
            return
        if hasattr(self.pattern, "finditer"):
            self.compiled_pattern = self.pattern
            self.pattern = self.pattern.pattern
            return
        raise TypeError("pattern must be a string or a compiled regex pattern")

    def _after_state_change(self):
        super()._after_state_change()
        if getattr(self, "use_regex", True):
            self._compile_pattern()

    def _split(self, text):
        """Return a lossless partition of *text* according to the regex."""
        chunks = []
        pos = 0
        for match in self.compiled_pattern.finditer(text):
            start, end = match.span()
            if start < pos:
                continue
            if start > pos:
                chunks.append(text[pos:start])
            if end > start:
                chunks.append(text[start:end])
            pos = max(pos, end)
        if pos < len(text):
            chunks.append(text[pos:])
        return chunks

    def _training_chunks(self, text):
        return [chunk.encode("utf-8") for chunk in self._split(text)]

    def encode_ordinary(self, text):
        """Encode text, treating registered special-token strings literally."""
        if not isinstance(text, str):
            raise TypeError("text must be a string")
        ids = []
        for chunk in self._split(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids


# Common names for the regex + byte-level tokenizer.
BBPETokenizer = RegexTokenizer
ByteLevelBPETokenizer = RegexTokenizer
BBPE = RegexTokenizer

__all__ = [
    "RegexTokenizer",
    "BBPETokenizer",
    "ByteLevelBPETokenizer",
    "BBPE",
    "GPT2_SPLIT_PATTERN",
    "GPT4_SPLIT_PATTERN",
]
