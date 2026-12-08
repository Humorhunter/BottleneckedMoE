import glob
import os
from functools import partial
from typing import Dict, Optional

import torch
from datasets import (
    DatasetDict,
    Features,
    IterableDataset,
    Sequence,
    Value,
    load_dataset,
    load_from_disk,
)
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer


def load_tokenizer(path: str, trust_remote_code: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _is_saved_dataset_dir(path: str) -> bool:
    if not os.path.isdir(path):
        return False
    markers = ("dataset_info.json", "dataset_dict.json", "state.json")
    return any(os.path.exists(os.path.join(path, marker)) for marker in markers)


def _list_data_files(source: str):
    if os.path.isdir(source):
        for pattern in ("*.parquet", "*.json", "*.jsonl", "*.txt"):
            files = glob.glob(os.path.join(source, "**", pattern), recursive=True)
            if files:
                return sorted(files)
        return []
    return sorted(glob.glob(source))


def _load_local_dataset(source: str, split: str = "train", streaming: bool = False):
    if _is_saved_dataset_dir(source):
        dataset = load_from_disk(source)
        if isinstance(dataset, DatasetDict):
            dataset = dataset[split] if split in dataset else dataset[next(iter(dataset.keys()))]
        return dataset
    files = _list_data_files(source)
    if not files:
        raise FileNotFoundError(
            f"No local dataset files found at {source!r}. "
            "Pre-download fineweb-edu under /data and set DATASET to that path."
        )
    first = files[0]
    if first.endswith(".parquet"):
        return load_dataset("parquet", data_files=files, split="train", streaming=streaming)
    if first.endswith(".json") or first.endswith(".jsonl"):
        return load_dataset("json", data_files=files, split="train", streaming=streaming)
    return load_dataset("text", data_files=files, split="train", streaming=streaming)


def _tokenize_batch(examples, tokenizer, text_key: str):
    encoded = tokenizer(
        examples[text_key],
        add_special_tokens=False,
        return_attention_mask=False,
    )
    return {"input_ids": encoded["input_ids"]}


def _group_texts(examples, seq_len: int, pad_token_id: int = 0):
    input_ids = []
    attention_mask = []
    for values in examples["input_ids"]:
        length = len(values)
        if length == 0:
            continue
        padded_length = ((length + seq_len - 1) // seq_len) * seq_len
        pad_length = padded_length - length
        tokens = list(values) + [pad_token_id] * pad_length
        mask = [1] * length + [0] * pad_length
        for start in range(0, padded_length, seq_len):
            input_ids.append(tokens[start : start + seq_len])
            attention_mask.append(mask[start : start + seq_len])
    return {"input_ids": input_ids, "attention_mask": attention_mask}


def build_lm_dataset(
    source: str,
    tokenizer,
    seq_len: int = 2048,
    split: str = "train",
    text_key: str = "text",
    max_samples: Optional[int] = None,
    num_proc: int = 8,
    streaming: bool = False,
):
    dataset = _load_local_dataset(source, split=split, streaming=streaming)
    tokenize_features = Features({"input_ids": Sequence(Value("int32"))})
    grouped_features = Features(
        {
            "input_ids": Sequence(Value("int32")),
            "attention_mask": Sequence(Value("int8")),
        }
    )
    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else (tokenizer.eos_token_id or 0)
    )
    group_fn = partial(_group_texts, seq_len=seq_len, pad_token_id=pad_token_id)
    streaming = streaming and isinstance(dataset, IterableDataset)

    if streaming:
        if max_samples is not None:
            dataset = dataset.take(max_samples)
        dataset = dataset.map(
            lambda examples: _tokenize_batch(examples, tokenizer, text_key),
            batched=True,
            remove_columns=dataset.column_names,
            features=tokenize_features,
        )
        dataset = dataset.map(
            group_fn,
            batched=True,
            remove_columns=["input_ids"],
            features=grouped_features,
        )
        return dataset

    if max_samples is not None and len(dataset) > max_samples:
        dataset = dataset.select(range(max_samples))

    dataset = dataset.map(
        lambda examples: _tokenize_batch(examples, tokenizer, text_key),
        batched=True,
        remove_columns=dataset.column_names,
        features=tokenize_features,
        num_proc=num_proc,
    )
    dataset = dataset.map(
        group_fn,
        batched=True,
        remove_columns=dataset.column_names,
        features=grouped_features,
        num_proc=num_proc,
    )
    return dataset


def collate_lm_batch(examples, pad_token_id: int = 0) -> Dict[str, torch.Tensor]:
    max_length = max(len(example["input_ids"]) for example in examples)
    batch_size = len(examples)
    input_ids = torch.full((batch_size, max_length), pad_token_id, dtype=torch.long)
    labels = torch.full((batch_size, max_length), -100, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_length), dtype=torch.long)
    for row, example in enumerate(examples):
        tokens = torch.tensor(example["input_ids"], dtype=torch.long)
        length = tokens.numel()
        input_ids[row, :length] = tokens
        if example.get("attention_mask") is not None:
            mask = torch.tensor(example["attention_mask"], dtype=torch.long)
        else:
            mask = torch.ones(length, dtype=torch.long)
        attention_mask[row, :length] = mask
        labels[row, :length] = torch.where(
            mask.bool(), tokens, torch.full_like(tokens, -100)
        )
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def build_dataloader(
    dataset,
    tokenizer,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 2,
    drop_last: bool = False,
    sampler=None,
) -> DataLoader:
    collate_fn = partial(collate_lm_batch, pad_token_id=tokenizer.pad_token_id or 0)
    if sampler is not None:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=num_workers,
            collate_fn=collate_fn,
            drop_last=drop_last,
        )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        drop_last=drop_last,
    )


def build_lm_dataloader(
    source: str,
    tokenizer,
    seq_len: int = 2048,
    split: str = "train",
    text_key: str = "text",
    max_samples: Optional[int] = None,
    batch_size: int = 4,
    num_workers: int = 4,
    shuffle: bool = True,
    drop_last: bool = True,
    streaming: bool = False,
    rank: int = 0,
    world_size: int = 1,
    num_proc: int = 8,
    shuffle_buffer: int = 10000,
    seed: int = 42,
):
    dataset = build_lm_dataset(
        source,
        tokenizer,
        seq_len=seq_len,
        split=split,
        text_key=text_key,
        max_samples=max_samples,
        num_proc=num_proc,
        streaming=streaming,
    )
    collate_fn = partial(collate_lm_batch, pad_token_id=tokenizer.pad_token_id or 0)
    streaming = streaming and isinstance(dataset, IterableDataset)

    if streaming:
        if world_size > 1:
            try:
                dataset = dataset.shard(num_shards=world_size, index=rank)
            except Exception:
                pass
        if shuffle:
            dataset = dataset.shuffle(buffer_size=shuffle_buffer, seed=seed)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            num_workers=0,
            collate_fn=collate_fn,
            drop_last=drop_last,
        )
        return loader, None

    sampler = None
    if world_size > 1:
        sampler = DistributedSampler(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=shuffle,
            drop_last=drop_last,
        )
    loader = build_dataloader(
        dataset,
        tokenizer,
        batch_size=batch_size,
        shuffle=shuffle and sampler is None,
        num_workers=num_workers,
        drop_last=drop_last,
        sampler=sampler,
    )
    return loader, sampler


def dataloader_stats(
    loader: DataLoader,
    seq_len: int,
    world_size: int = 1,
    grad_accum: int = 1,
) -> Dict[str, int]:
    try:
        dataset_sequences = len(loader.dataset)
    except (TypeError, AttributeError, NotImplementedError):
        dataset_sequences = -1
    try:
        batches_per_epoch = len(loader)
    except (TypeError, AttributeError, NotImplementedError):
        batches_per_epoch = -1

    batch_size = int(getattr(loader, "batch_size", 0) or 0)
    grad_accum = max(1, int(grad_accum))
    sequences_per_step = batch_size * world_size * grad_accum
    tokens_per_step = sequences_per_step * seq_len
    optimizer_steps_per_epoch = (
        batches_per_epoch // grad_accum if batches_per_epoch >= 0 else -1
    )
    sequences_per_epoch = (
        batches_per_epoch * batch_size * world_size
        if batches_per_epoch >= 0
        else -1
    )
    tokens_per_epoch = (
        sequences_per_epoch * seq_len if sequences_per_epoch >= 0 else -1
    )
    return {
        "dataset_sequences": dataset_sequences,
        "dataset_tokens": (
            dataset_sequences * seq_len if dataset_sequences >= 0 else -1
        ),
        "batches_per_epoch": batches_per_epoch,
        "optimizer_steps_per_epoch": optimizer_steps_per_epoch,
        "sequences_per_epoch": sequences_per_epoch,
        "tokens_per_epoch": tokens_per_epoch,
        "batch_size": batch_size,
        "sequences_per_step": sequences_per_step,
        "tokens_per_step": tokens_per_step,
    }


def count_non_padding_tokens(dataset) -> int:
    if isinstance(dataset, IterableDataset):
        return -1
    try:
        column = dataset.data.column("attention_mask")
    except (AttributeError, KeyError, ValueError):
        return -1
    try:
        import pyarrow.compute as pc
    except ImportError:
        return -1

    total = 0
    for chunk in column.chunks:
        values = pc.list_flatten(chunk)
        total += int(pc.sum(values).as_py() or 0)
    return total
