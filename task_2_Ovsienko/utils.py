import torch


class LMCrossEntropyLoss(torch.nn.CrossEntropyLoss):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        
    def forward(self, outputs, tokens, tokens_lens):
        """
        :param torch.Tensor outputs: Output from LM.forward. Shape: [T, B, V]
        :param torch.Tensor tokens: Batch of tokens. Shape: [T, B]
        :param torch.Tensor tokens_lens: Length of each sequence in batch
        :return torch.Tensor: CrossEntropyLoss between corresponding logits and tokens
        """
        tokens=tokens.transpose(0, 1)
        packed_outputs = torch.nn.utils.rnn.pack_padded_sequence(outputs[:-1],
                                                                 tokens_lens - 1,
                                                                 batch_first=False,
                                                                 enforce_sorted=False).data
        packed_tokens = torch.nn.utils.rnn.pack_padded_sequence(tokens[1:],
                                                                tokens_lens - 1,
                                                                batch_first=False,
                                                                enforce_sorted=False).data

        return super().forward(packed_outputs, packed_tokens)
    

class LMAccuracy(torch.nn.Module):
    def __init__(self):
        super().__init__()
        
    def forward(self, outputs, tokens, tokens_lens):
        """
        :param torch.Tensor outputs: Output from LM.forward. Shape: [T, B, V]
        :param torch.Tensor tokens: Batch of tokens. Shape: [T, B]
        :param torch.Tensor tokens_lens: Length of each sequence in batch
        :return torch.Tensor: Accuracy for given logits and tokens
        """
        tokens=tokens.transpose(0, 1)
        packed_outputs = torch.nn.utils.rnn.pack_padded_sequence(outputs[:-1],
                                                                 tokens_lens - 1,
                                                                 batch_first=False,
                                                                 enforce_sorted=False).data
        packed_tokens = torch.nn.utils.rnn.pack_padded_sequence(tokens[1:],
                                                                tokens_lens - 1,
                                                                batch_first=False,
                                                                enforce_sorted=False).data

        return (torch.argmax(packed_outputs,
                             dim=-1) == packed_tokens).float().mean()
