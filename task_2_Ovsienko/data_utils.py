from typing import Optional

import torch
from torch.utils.data.dataset import Dataset
from torch.utils.data import Sampler, IterableDataset
from transformers import AutoTokenizer
from collections import defaultdict
import random


MAX_LENGTH = 256


class BaseDataset(Dataset):
    def __init__(self, data_path: str, tokenizer: AutoTokenizer, max_length: int = MAX_LENGTH):
        self.max_length = max_length
        self.tokenizer = tokenizer
        self.samples = []
        with open(data_path, "r", encoding="utf-8") as data_file:
            for line in data_file:
                if line.strip():
                    self.samples.append(line)
    
    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx: int):
        el = self.samples[idx]
        input_ids = self.tokenizer(el)['input_ids']
        input_ids = input_ids[:self.max_length]
        length = len(input_ids)
        if len(input_ids) < self.max_length:
            input_ids = input_ids + [self.tokenizer.pad_token_id] * (self.max_length - len(input_ids))
        return torch.tensor(input_ids, dtype=torch.int64), length


class StandardDataset(Dataset):
    def __init__(self, data_path: str, tokenizer: AutoTokenizer, max_length: int = MAX_LENGTH):
        ### YOUR CODE HERE
        self.max_length = max_length
        self.tokenizer = tokenizer
        self.samples = []
        with open(data_path, "r", encoding="utf-8") as data_file:
            for line in data_file:
                if line.strip():
                    self.samples.append(line)
    
    def __len__(self):
        ### YOUR CODE HERE
        return len(self.samples)

    def __getitem__(self, idx: int):
        ### YOUR CODE HERE
        el = self.samples[idx]
        input_ids = self.tokenizer(el)['input_ids']
        input_ids = input_ids[:self.max_length]
        length = len(input_ids)
        return torch.tensor(input_ids, dtype=torch.int64), length


class SequencedDataset(IterableDataset):
    """
    Собирает все сэмплы батча в одну длинную последовательность
    """

    def __init__(
            self,
            data_path: str,
            tokenizer: AutoTokenizer,
            batch_size: int,
            max_length: int = MAX_LENGTH
    ):
        self.batch_size = batch_size
        self.max_length = max_length
        self.tokenizer = tokenizer
        self.samples = []

        with open(data_path, "r", encoding="utf-8") as data_file:
            for line in data_file:
                if line.strip():
                    self.samples.append(line)

    def __iter__(self):
        indices = list(range(len(self.samples)))
        random.shuffle(indices)

        current_batch = []
        current_total_length = 0

        for idx in indices:
            sample = self.samples[idx]
            input_ids = self.tokenizer(sample)['input_ids']
            input_ids = input_ids[:self.max_length]
            length = len(input_ids)

            if current_total_length + length > self.max_length and current_batch:
                yield self.collate_data(current_batch)
                current_batch = []
                current_total_length = 0

            current_batch.append({
                'tokens': input_ids,
                'length': length
            })
            current_total_length += length

            if len(current_batch) >= self.batch_size or current_total_length >= self.max_length:
                yield self.collate_data(current_batch)
                current_batch = []
                current_total_length = 0

        if current_batch:
            yield self.collate_data(current_batch)

    def collate_data(self, batch):
        all_tokens = []
        segment_boundaries = []
        segment_lengths = []
        current_position = 0

        for sample in batch:
            tokens = sample['tokens']
            length = sample['length']

            if current_position + length > self.max_length:
                available_length = self.max_length - current_position
                if available_length > 0:
                    tokens = tokens[:available_length]
                    length = available_length
                else:
                    break

            all_tokens.extend(tokens)
            segment_boundaries.append(
                (current_position, current_position + length))
            segment_lengths.append(length)
            current_position += length

        all_tokens = all_tokens[:self.max_length]
        total_length = len(all_tokens)

        tokens_tensor = torch.full((self.max_length,),
                                   self.tokenizer.pad_token_id,
                                   dtype=torch.int64)
        tokens_tensor[:total_length] = torch.tensor(all_tokens,
                                                    dtype=torch.int64)

        attention_mask = torch.tril(
            torch.ones(self.max_length, self.max_length, dtype=torch.bool))

        for i, (start_i, end_i) in enumerate(segment_boundaries):
            for j, (start_j, end_j) in enumerate(segment_boundaries):
                if i != j:
                    attention_mask[start_i:end_i, start_j:end_j] = 0

        if total_length < self.max_length:
            attention_mask[total_length:, :] = 0
            attention_mask[:, total_length:] = 0

        return {
            'tokens': tokens_tensor.unsqueeze(0),
            'lengthes': torch.tensor([total_length], dtype=torch.int64),
            'attention_mask': attention_mask,
            'total_length': total_length,
            'segment_boundaries': segment_boundaries,
            'num_segments': len(batch)
        }


def base_collate_fn(
    batch: list[tuple[str, torch.Tensor]],
    pad_token_id: int = 0
) -> tuple[torch.Tensor, torch.Tensor]:
    batch_processed = torch.stack([el[0] for el in batch])
    lengthes = torch.tensor([el[1] for el in batch])
    return {
        'tokens': batch_processed, 
        'lengthes': lengthes, 
        'attention_mask': None
    }


def collate_fn(
    batch: list[tuple[str, torch.Tensor]],
    pad_token_id: int = 0,
    num_heads: int = 8
) -> tuple[torch.Tensor, torch.Tensor]:
    ### YOUR CODE HERE
    tokens = [el[0] for el in batch]
    lengthes = torch.tensor([el[1] for el in batch])

    max_len = max(token.size(0) for token in tokens)

    padded_tokens = []
    for token in tokens:
        pad_size = max_len - token.size(0)
        if pad_size > 0:
            padded_token = torch.cat([token,
                                      torch.full((pad_size,), pad_token_id,
                                                 dtype=torch.int64)])
        else:
            padded_token = token
        padded_tokens.append(padded_token)

    padded_tokens = torch.stack(padded_tokens)

    attention_mask = torch.ones(len(batch) * num_heads, max_len, max_len, dtype=torch.bool)
    for i, length in enumerate(lengthes):
        causal_mask = torch.tril(
            torch.ones(max_len, max_len, dtype=torch.bool))
        padding_mask = torch.arange(max_len) < length
        combined_mask = causal_mask & padding_mask.unsqueeze(
            0) & padding_mask.unsqueeze(1)

        for head in range(num_heads):
            attention_mask[i * num_heads + head] = combined_mask

    return {
        'tokens': padded_tokens,
        'lengthes': lengthes,
        'attention_mask': attention_mask
    }
    


class BalancedBatchSampler(Sampler):
    def __init__(self, dataset, k: int, batch_size: int):
        ### YOUR CODE HERE
        self.dataset = dataset
        self.k = k
        self.batch_size = batch_size

        self.length_to_indices = defaultdict(list)

        for idx in range(len(dataset)):
            _, length = dataset[idx]
            self.length_to_indices[length].append(idx)

        self.unique_lengths = sorted(self.length_to_indices.keys())

        for length in self.unique_lengths:
            random.shuffle(self.length_to_indices[length])

    def __len__(self):
        ### YOUR CODE HERE
        total_samples = sum(len(indices) for indices in self.length_to_indices.values())
        return (total_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        ### YOUR CODE HERE
        length_to_indices = {k: v.copy() for k, v in self.length_to_indices.items()}

        available_lengths = [length for length in self.unique_lengths if length_to_indices[length]]
        random.shuffle(available_lengths)

        while available_lengths:
            current_length = available_lengths[0]

            min_len = current_length
            max_len = current_length + self.k

            batch_indices = []

            for length in range(min_len, max_len + 1):
                if length in length_to_indices and length_to_indices[length]:
                    take_count = min(len(length_to_indices[length]), self.batch_size - len(batch_indices))

                    batch_indices.extend(length_to_indices[length][:take_count])
                    length_to_indices[length] = length_to_indices[length][take_count:]

                    if len(batch_indices) >= self.batch_size:
                        break

            if batch_indices:
                yield batch_indices

            available_lengths = [length for length in self.unique_lengths if
                                 length_to_indices[length]]
            random.shuffle(available_lengths)