import os
from collections.abc import Iterable
from pathlib import Path

import tiktoken
from tokenizers import Tokenizer, decoders, pre_tokenizers, trainers
from tokenizers.models import BPE

EOT_TOKEN = "<|endoftext|>"


class CharTokenizer:
    def __init__(self, stoi: dict[str, int], itos: dict[int, str]):
        self.stoi = stoi
        self.itos = itos
        self.vocab_size = len(stoi)

    @classmethod
    def from_vocab(cls, vocab: list[str]) -> "CharTokenizer":
        stoi = {char: token_id for token_id, char in enumerate(vocab)}
        itos = {token_id: char for token_id, char in enumerate(vocab)}
        return cls(stoi, itos)

    @classmethod
    def from_text(cls, text: str) -> "CharTokenizer":
        return cls.from_vocab(sorted(set(text)))

    def encode(self, text: str) -> list[int]:
        return [self.stoi[char] for char in text if char in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.itos[token_id] for token_id in ids)


class BPETokenizer:
    def __init__(self, inner: Tokenizer):
        self._inner = inner
        self.vocab_size = inner.get_vocab_size()
        self.eot_token_id = inner.token_to_id(EOT_TOKEN)

    @classmethod
    def train_from_iterator(
        cls,
        iterator: Iterable[list[str] | str],
        vocab_size: int = 10_000,
        length: int | None = None,
    ) -> "BPETokenizer":
        inner = Tokenizer(BPE())
        inner.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        inner.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=[EOT_TOKEN],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        inner.train_from_iterator(iterator, trainer=trainer, length=length)
        return cls(inner)

    def encode(self, text: str) -> list[int]:
        return self._inner.encode(text).ids

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return [encoding.ids for encoding in self._inner.encode_batch(texts)]

    def decode(self, ids: list[int]) -> str:
        return self._inner.decode(ids, skip_special_tokens=False)

    def save(self, path: str | Path) -> None:
        self._inner.save(str(path))

    @classmethod
    def load(cls, path: str | Path) -> "BPETokenizer":
        return cls(Tokenizer.from_file(str(path)))

    def to_json(self) -> str:
        return self._inner.to_str()

    @classmethod
    def from_json(cls, payload: str) -> "BPETokenizer":
        return cls(Tokenizer.from_str(payload))


class TiktokenTokenizer:
    def __init__(self, encoding_name: str = "gpt2"):
        self.encoding_name = encoding_name
        self._inner = tiktoken.get_encoding(encoding_name)
        self.vocab_size = self._inner.n_vocab
        self.eot_token_id = self._inner.eot_token

    def encode(self, text: str) -> list[int]:
        return self._inner.encode_ordinary(text)

    def encode_batch(self, texts: list[str]) -> list[list[int]]:
        return self._inner.encode_ordinary_batch(
            texts, num_threads=os.cpu_count() or 8
        )

    def decode(self, ids: list[int]) -> str:
        return self._inner.decode(ids)


AnyTokenizer = BPETokenizer | CharTokenizer | TiktokenTokenizer


def serialize_tokenizer(tokenizer: AnyTokenizer) -> dict:
    if isinstance(tokenizer, TiktokenTokenizer):
        return {
            "tokenizer_type": "tiktoken",
            "encoding_name": tokenizer.encoding_name,
        }
    if isinstance(tokenizer, BPETokenizer):
        return {
            "tokenizer_type": "bpe",
            "tokenizer_json": tokenizer.to_json(),
        }
    return {
        "tokenizer_type": "char",
        "stoi": tokenizer.stoi,
        "itos": tokenizer.itos,
    }


def load_tokenizer_from_checkpoint(checkpoint: dict) -> AnyTokenizer:
    if checkpoint.get("tokenizer_type") == "tiktoken":
        return TiktokenTokenizer(checkpoint["encoding_name"])
    if "tokenizer_json" in checkpoint:
        return BPETokenizer.from_json(checkpoint["tokenizer_json"])
    return CharTokenizer(checkpoint["stoi"], checkpoint["itos"])
