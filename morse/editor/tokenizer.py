"""Character-level SMILES tokenization required for editor inference."""

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class SmilesTokenizer:
    def __init__(self, vocab_path, device=None):
        self.sos_char = "<"
        self.eos_char = ">"
        self.pad_char = "_"
        self.unk_char = "?"
        vocab = pd.read_csv(vocab_path, index_col=0).iloc[:, 0].tolist()
        self.idx2char = vocab
        self.char2idx = {char: idx for idx, char in enumerate(vocab)}
        self.device = torch.device("cpu") if device is None else torch.device(device)

    @property
    def pad_idx(self):
        return self.char2idx[self.pad_char]

    @property
    def eos_idx(self):
        return self.char2idx[self.eos_char]

    @property
    def unk_idx(self):
        return self.char2idx[self.unk_char]

    def encode(self, smiles, max_seqlen):
        encoded = np.full((len(smiles), int(max_seqlen)), self.pad_idx, dtype=np.int64)
        for row, smi in enumerate(smiles):
            for col, char in enumerate(smi[: int(max_seqlen)]):
                encoded[row, col] = self.char2idx.get(char, self.unk_idx)
        return torch.as_tensor(encoded, dtype=torch.long, device=self.device)

    def decode(self, encoded):
        return [self._decode(row) for row in encoded]

    def _decode(self, indices):
        chars = []
        for raw_idx in indices:
            idx = int(raw_idx)
            if idx in (self.pad_idx, self.unk_idx):
                break
            if idx == self.eos_idx:
                break
            char = self.idx2char[idx]
            if char != self.sos_char:
                chars.append(char)
        return "".join(chars)


class InferenceSmilesDataset(Dataset, SmilesTokenizer):
    def __init__(self, path, vocab_path, device=None):
        Dataset.__init__(self)
        SmilesTokenizer.__init__(self, vocab_path, device=device)
        self.smiles = pd.read_csv(path, header=None).iloc[:, 0].astype(str).tolist()

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        wrapped = self.sos_char + self.smiles[idx] + self.eos_char
        return {"smiles_s": wrapped, "length_s": len(wrapped)}
