import time
import torch
from torch import nn
from torch.profiler import profile, ProfilerActivity
import numpy as np
import random
from tqdm.auto import tqdm
from typing import Callable

from argparse import ArgumentParser

from torch.utils.data import DataLoader
import data_utils
from positional_encoding import PositionalEncoding
from functools import partial
from transformers import AutoTokenizer

import amp
import utils


def set_global_seed(seed: int) -> None:
    """
    Set global seed for reproducibility.
    """
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    np.random.seed(seed)


class GPT2LikeModel(torch.nn.Module):
    def __init__(self, vocab_size, embedding_dim=512, hidden_dim=1024,
                 num_heads=8,
                 max_length=data_utils.MAX_LENGTH):
        super().__init__()
        self.num_heads = num_heads
        self.embedding = torch.nn.Embedding(vocab_size, embedding_dim)
        self.positional_encoding = PositionalEncoding(embedding_dim,
                                                      max_len=max_length)
        self.hidden_projector = nn.Linear(embedding_dim, hidden_dim)
        # self.hidden_projector2 = nn.Linear(embedding_dim, hidden_dim)
        self.decoder = torch.nn.TransformerDecoderLayer(d_model=hidden_dim,
                                                        nhead=num_heads)
        self.output_linear = torch.nn.Linear(hidden_dim, vocab_size)

    def forward(self, x, attention_mask):
        x = x.transpose(0, 1)  # as we don't use batch first
        x = self.embedding(x)
        x = self.positional_encoding(x)
        x = self.hidden_projector(x)
        # y = self.hidden_projector2(x)

        if attention_mask is not None:
            attention_mask = attention_mask.to(x.device)
            if attention_mask.dtype == torch.bool:
                attention_mask = attention_mask.to(torch.float32).masked_fill_(
                    attention_mask.logical_not(), float("-inf"))
                attention_mask = attention_mask.to(x.dtype)

        out = self.decoder(tgt=x, memory=x, tgt_mask=attention_mask,
                           memory_mask=attention_mask)
        out = self.output_linear(out)
        return out


def get_gpt2_model(vocab_size) -> torch.nn.Module:
    return GPT2LikeModel(vocab_size)


def get_dataloader(dataloader_type, batch_size, path, k):
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    dataloader = None
    if dataloader_type == 'base':
        ds = data_utils.BaseDataset(path, tokenizer)
        collate = partial(data_utils.base_collate_fn,
                          pad_token_id=tokenizer.pad_token_id)
        dataloader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                                collate_fn=collate, pin_memory=True)
    if dataloader_type == 'standard':
        ### YOUR CODE HERE
        # prepare dataloader with StandardDataset and collate_fn
        ds = data_utils.StandardDataset(path, tokenizer)
        collate = partial(data_utils.collate_fn,
                          pad_token_id=tokenizer.pad_token_id)
        dataloader = DataLoader(ds, batch_size=batch_size, shuffle=True,
                                collate_fn=collate, pin_memory=True)
    if dataloader_type == 'balanced':
        ### YOUR CODE HERE
        # prepare dataloader with StandardDataset collate_fn and BalancedBatchSampler
        ds = data_utils.StandardDataset(path, tokenizer)
        collate = partial(data_utils.collate_fn,
                          pad_token_id=tokenizer.pad_token_id)
        sampler = data_utils.BalancedBatchSampler(ds, k=k,
                                                  batch_size=batch_size)
        dataloader = DataLoader(ds, batch_sampler=sampler, collate_fn=collate,
                                pin_memory=True)
    if dataloader_type == 'sequenced':
        ### YOUR CODE HERE
        # prepare SequencedDataset
        ds = data_utils.SequencedDataset(
            data_path=path,
            tokenizer=tokenizer,
            batch_size=batch_size,
            max_length=data_utils.MAX_LENGTH
        )

        dataloader = DataLoader(ds, batch_size=None, pin_memory=True)

    return dataloader


def train_epoch(
        train_loader: DataLoader,
        model: torch.nn.Module,
        criterion: torch.nn.modules.loss._Loss,
        metric: Callable,
        optimizer: torch.optim.Optimizer,
        device: torch.device,
        training_kind: str,
        scaler: None | amp.StaticGradScaler | amp.DynamicGradScaler,
) -> None:
    model.train()
    pbar = tqdm(enumerate(train_loader))

    total_time = 0.0
    num_batches = 0
    losses = []
    accuracies = []
    memory_usage = []

    torch.cuda.empty_cache()
    initial_memory = torch.cuda.memory_allocated(device) / 1024 ** 2  # MB

    for i, data in pbar:
        start_time = torch.cuda.Event(enable_timing=True)
        end_time = torch.cuda.Event(enable_timing=True)

        start_time.record()

        memory_before = torch.cuda.memory_allocated(device) / 1024 ** 2

        tokens, tokens_lens, attention_mask = data['tokens'].to(device), data[
            'lengthes'], data['attention_mask']

        memory_after_data = torch.cuda.memory_allocated(device) / 1024 ** 2

        # obtain loss value depending on training_kind
        ### YOUR CODE HERE
        optimizer.zero_grad(set_to_none=True)
        if training_kind == 'fp32':
            # compute grads without scaling
            ### YOUR CODE HERE
            outputs = model(tokens, attention_mask)
            loss = criterion(outputs, tokens, tokens_lens)
            loss.backward()
            optimizer.step()
        elif training_kind == 'fp16':
            with amp.Autocast(enabled=True, dtype=torch.float16):
                outputs = model(tokens, attention_mask)
                loss = criterion(outputs, tokens, tokens_lens)
            loss.backward()
            optimizer.step()
        elif training_kind in ['fp16_static_scaler',
                               'fp16_dynamic_scaler']:
            # compute grads with scaling
            ### YOUR CODE HERE
            with amp.Autocast(enabled=True, dtype=torch.float16):
                outputs = model(tokens, attention_mask)
                loss = criterion(outputs, tokens, tokens_lens)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()

        memory_after_training = torch.cuda.memory_allocated(device) / 1024 ** 2

        memory_usage.append({
            'before_batch': memory_before,
            'after_data_load': memory_after_data,
            'after_training': memory_after_training,
            'data_memory': memory_after_data - memory_before
        })

        end_time.record()
        torch.cuda.synchronize()
        batch_time = start_time.elapsed_time(end_time)
        total_time += batch_time
        num_batches += 1

        accuracy = metric(outputs, tokens, tokens_lens)

        loss_val = loss.detach().cpu()
        accuracy_val = accuracy.detach().cpu()

        losses.append(loss_val)
        accuracies.append(accuracy_val)

        pbar.set_description(f"Loss: {loss_val} "
                             f"Accuracy: {accuracy_val * 100} "
                             f"Memory: {memory_after_training - initial_memory:.1f}MB")

    avg_batch_time = total_time / num_batches if num_batches > 0 else 0
    avg_memory = np.mean([m['data_memory'] for m in memory_usage])
    max_memory = torch.cuda.max_memory_allocated(device) / 1024 ** 2

    return avg_batch_time, np.mean(losses), np.mean(
        accuracies), avg_memory, max_memory


def parse_args():
    parser = ArgumentParser(description="Training Acceleration Task")
    parser.add_argument("--training_kind",
                        choices=["fp32", "fp16", "fp16_static_scaler",
                                 "fp16_dynamic_scaler"], default="fp32",
                        help="Training kind (dtype and scaler)")
    parser.add_argument("--batch_size", type=int, default=32,
                        help='Batch size')
    parser.add_argument("--num_epochs", type=int, default=1,
                        help='Number of epochs')

    parser.add_argument("--dataloader",
                        choices=["base", "standard", "balanced", "sequenced"],
                        default="base", help="Dataloader type")
    parser.add_argument("--path", type=str,
                        default='data/validation-00000-of-00001.txt',
                        help='Dataset path')
    parser.add_argument("--k", type=int, default=20, help='k for balanced')

    return parser.parse_args()


def train():
    set_global_seed(42)
    args = parse_args()
    device = torch.device("cuda:0")

    print(f"Using GPU: {torch.cuda.get_device_name(device)}")
    print(f"Training kind: {args.training_kind}")

    start_time = time.time()

    dataloader = get_dataloader(args.dataloader, args.batch_size, args.path, args.k)

    model = get_gpt2_model(dataloader.dataset.tokenizer.vocab_size).to(device)
    model = torch.compile(model)

    torch.cuda.reset_peak_memory_stats()

    criterion = utils.LMCrossEntropyLoss()
    metric = utils.LMAccuracy()

    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    optimizer.step = torch.compile(optimizer.step)

    scaler = None
    if args.training_kind == 'fp16_static_scaler':
        # initialize static scaler
        ### YOUR CODE HERE
        scaler = amp.StaticGradScaler(scale=2.0 ** 6)
    elif args.training_kind == 'fp16_dynamic_scaler':
        # initialize dynamic scaler
        ### YOUR CODE HERE
        scaler = amp.DynamicGradScaler(
            scale=2.0 ** 6,
            factor=2.0,
            patience=1000,
            min_scale=1.0,
            max_scale=2.0 ** 16
        )

    num_epochs = args.num_epochs
    results = {
        'losses': [],
        'accuracies': [],
        'batch_times': [],
        'max_memory_allocated': 0
    }

    with profile(
            schedule=torch.profiler.schedule(wait=1, warmup=1, active=3,
                                             repeat=1),
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
            record_shapes=True,
            with_stack=True,
    ) as prof:

        for epoch in range(0, num_epochs):
            print(f"Epoch {epoch + 1}/{num_epochs}")
            avg_batch_time, avg_loss, avg_accuracy, avg_memory, max_memory = train_epoch(
                train_loader=dataloader,
                model=model,
                criterion=criterion,
                metric=metric,
                optimizer=optimizer,
                device=device,
                training_kind=args.training_kind,
                scaler=scaler
            )

            results['batch_times'].append(avg_batch_time)
            results['losses'].append(avg_loss)
            results['accuracies'].append(avg_accuracy)

            print(
                f"Epoch {epoch + 1} - Avg Loss: {avg_loss:.4f}, Avg Accuracy: {avg_accuracy:.4f}, Avg Batch Time: {avg_batch_time:.2f}ms")

            prof.step()

    prof.export_chrome_trace("trace.json")

    total_time = time.time() - start_time
    peak_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)

    results['total_time'] = total_time
    results['max_memory_allocated'] = peak_memory

    print(
        f"\n=== RESULTS FOR '{args.training_kind}' - '{args.dataloader}' DATALOADER ===")
    print(f"Total training time: {total_time:.2f} seconds")
    print(f"Peak GPU memory: {peak_memory:.2f} MB")
    print(f"Average batch time: {np.mean(results['batch_times']):.2f} ms")
    print(f"Final accuracy: {results['accuracies'][-1]:.4f}")

    return results


if __name__ == '__main__':
    train()
