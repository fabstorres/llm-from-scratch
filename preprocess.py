import argparse
import json
import os
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from tqdm import tqdm

from tokenizer import BPETokenizer, EOT_TOKEN, TiktokenTokenizer

MAX_UINT16_VOCAB = np.iinfo(np.uint16).max + 1


def read_batches(files, batch_size=512):
    for path in files:
        parquet = pq.ParquetFile(path)
        for batch in parquet.iter_batches(batch_size=batch_size, columns=["text"]):
            yield [text or "" for text in batch.column("text").to_pylist()]


def format_vocab_tag(vocab_size: int) -> str:
    if vocab_size >= 1000 and vocab_size % 1000 == 0:
        return f"{vocab_size // 1000}k"
    return str(vocab_size)


def serialize_to_bin_file(
    folder_path,
    output_path=None,
    vocab_size=10_000,
    train_shards=4,
    tokenizer_path=None,
    tiktoken_encoding=None,
):
    if tokenizer_path is not None and tiktoken_encoding is not None:
        raise ValueError("Specify either --tokenizer or --tiktoken, not both")

    folder = Path(folder_path)
    files = sorted(folder.rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {folder}")

    if tiktoken_encoding is not None:
        tokenizer = TiktokenTokenizer(tiktoken_encoding)
        if tokenizer.vocab_size > MAX_UINT16_VOCAB:
            raise ValueError(
                f"Tiktoken encoding {tiktoken_encoding!r} ({tokenizer.vocab_size:,} tokens) "
                f"does not fit in uint16"
            )
        default_name = f"openwebtext_{tiktoken_encoding}.bin"
        output = Path(output_path) if output_path else folder / default_name
        output.parent.mkdir(parents=True, exist_ok=True)
        metadata = {
            "dtype": "uint16",
            "tokenizer_type": "tiktoken",
            "encoding_name": tokenizer.encoding_name,
            "vocab_size": tokenizer.vocab_size,
        }
        tokenizer_desc = f"tiktoken:{tokenizer.encoding_name}"
    else:
        if tokenizer_path is not None:
            tok_path = Path(tokenizer_path)
            tokenizer = BPETokenizer.load(tok_path)
            if tokenizer.vocab_size > MAX_UINT16_VOCAB:
                raise ValueError("Tokenizer vocabulary does not fit in uint16")
        else:
            if vocab_size > MAX_UINT16_VOCAB:
                raise ValueError("Tokenizer vocabulary does not fit in uint16")
            training_files = files if train_shards <= 0 else files[:train_shards]
            training_docs = sum(
                pq.ParquetFile(path).metadata.num_rows for path in training_files
            )
            tokenizer = BPETokenizer.train_from_iterator(
                read_batches(training_files),
                vocab_size=vocab_size,
                length=training_docs,
            )
            tok_path = None

        if tokenizer.eot_token_id is None:
            raise ValueError(
                f"Tokenizer is missing required special token {EOT_TOKEN!r}"
            )

        default_name = f"openwebtext_bpe{format_vocab_tag(tokenizer.vocab_size)}.bin"
        output = Path(output_path) if output_path else folder / default_name
        output.parent.mkdir(parents=True, exist_ok=True)

        if tok_path is None:
            tok_path = output.with_suffix(".tokenizer.json")
            tokenizer.save(tok_path)

        tokenizer_ref = os.path.relpath(tok_path.resolve(), output.parent.resolve())
        metadata = {
            "dtype": "uint16",
            "tokenizer_type": "bpe",
            "tokenizer_file": tokenizer_ref,
            "vocab_size": tokenizer.vocab_size,
        }
        tokenizer_desc = str(tok_path)

    metadata_path = output.with_suffix(output.suffix + ".json")
    with metadata_path.open("w", encoding="utf-8") as metadata_file:
        json.dump(metadata, metadata_file, ensure_ascii=False)

    total_docs = sum(pq.ParquetFile(path).metadata.num_rows for path in files)
    total_tokens = 0
    eot_id = tokenizer.eot_token_id
    progress = tqdm(total=total_docs, desc="Writing tokens", unit=" docs", mininterval=5)
    with output.open("wb") as bin_file:
        for texts in read_batches(files):
            token_ids: list[int] = []
            for doc_ids in tokenizer.encode_batch(texts):
                token_ids.extend(doc_ids)
                token_ids.append(eot_id)
            np.asarray(token_ids, dtype=np.uint16).tofile(bin_file)
            total_tokens += len(token_ids)
            progress.update(len(texts))
    progress.close()

    print(f"Wrote {output}")
    print(f"Wrote {metadata_path}")
    print(f"Tokenizer: {tokenizer_desc}")
    print(f"Vocabulary size: {tokenizer.vocab_size:,}")
    print(f"Total tokens: {total_tokens:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder_path", nargs="?", default="data/openwebtext")
    parser.add_argument("--output")
    parser.add_argument("--vocab-size", type=int, default=10_000)
    parser.add_argument("--train-shards", type=int, default=4)
    parser.add_argument("--tokenizer")
    parser.add_argument("--tiktoken")
    args = parser.parse_args()
    serialize_to_bin_file(
        args.folder_path,
        output_path=args.output,
        vocab_size=args.vocab_size,
        train_shards=args.train_shards,
        tokenizer_path=args.tokenizer,
        tiktoken_encoding=args.tiktoken,
    )
