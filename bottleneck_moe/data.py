import os
from functools import partial
from typing import Dict, Optional

import torch
from datasets import load_dataset
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from transformers import AutoTokenizer


def load_tokenizer(path: str, trust_remote_code: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def _load_raw_dataset(source: str, split: str, name: Optional[str], streaming: bool = False):
    if os.path.exists(source):
        if source.endswith(".json") or source.endswith(".jsonl"):
            return load_dataset("json", data_files=source, split="train", streaming=streaming)
        return load_dataset("text", data_files=source, split="train", streaming=streaming)
    return load_dataset(source, name=name, split=split, streaming=streaming)


def _tokenize_batch(examples, tokenizer, text_key: str):
    return tokenizer(
        examples[text_key],
        add_special_tokens=False,
        return_attention_mask=False,
    )


def _group_texts(examples, seq_len: int):
    concatenated = []
    for values in examples["input_ids"]:
        concatenated.extend(values)
    total = (len(concatenated) // seq_len) * seq_len
    concatenated = concatenated[:total]
    input_ids = [
        concatenated[index : index + seq_len]
        for index in range(0, total, seq_len)
    ]
    return {"input_ids": input_ids, "labels": [list(ids) for ids in input_ids]}


def build_lm_dataset(
    source: str,
    tokenizer,
    seq_len: int = 2048,
    split: str = "train",
    name: Optional[str] = None,
    text_key: str = "text",
    max_samples: Optional[int] = None,
    num_proc: int = 8,
    streaming: bool = False,
):
    dataset = _load_raw_dataset(source, split, name, streaming=streaming)

    if streaming:
        if max_samples is not None:
            dataset = dataset.take(max_samples)
        remove_columns = [column for column in dataset.column_names if column != text_key]
        dataset = dataset.map(
            lambda examples: _tokenize_batch(examples, tokenizer, text_key),
            batched=True,
            remove_columns=remove_columns,
        )
        dataset = dataset.map(
            lambda examples: _group_texts(examples, seq_len),
            batched=True,
            remove_columns=["input_ids"],
        )
        return dataset

    if max_samples is not None and len(dataset) > max_samples:
        dataset = dataset.select(range(max_samples))

    remove_columns = [column for column in dataset.column_names if column != text_key]
    dataset = dataset.map(
        lambda examples: _tokenize_batch(examples, tokenizer, text_key),
        batched=True,
        remove_columns=remove_columns,
        num_proc=num_proc,
    )
    dataset = dataset.map(
        lambda examples: _group_texts(examples, seq_len),
        batched=True,
        remove_columns=dataset.column_names,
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
        length = len(example["input_ids"])
        input_ids[row, :length] = torch.tensor(example["input_ids"], dtype=torch.long)
        labels[row, :length] = torch.tensor(example["labels"], dtype=torch.long)
        attention_mask[row, :length] = 1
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
    name: Optional[str] = None,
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
        name=name,
        text_key=text_key,
        max_samples=max_samples,
        num_proc=num_proc,
        streaming=streaming,
    )
    collate_fn = partial(collate_lm_batch, pad_token_id=tokenizer.pad_token_id or 0)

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
