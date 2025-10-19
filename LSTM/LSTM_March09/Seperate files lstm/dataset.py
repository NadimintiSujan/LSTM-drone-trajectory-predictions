# dataset.py
import os
import numpy as np
import torch
import torch.utils.data
from tqdm import tqdm
from bisect import bisect

class _NPZDataset(torch.utils.data.Dataset):
    def __init__(self, root, sequence_length=50):
        self.sequence_length = sequence_length
        self._files = [os.path.join(root, f) for f in os.listdir(root) if f.endswith(".npz")]
        self._files.sort()
        self._buffer = []
        self._cum_size = [0]
        self.load_next_buffer()

    def load_next_buffer(self):
        self._buffer = []
        self._cum_size = [0]

        for f in tqdm(self._files, desc="Loading NPZ files", unit="file"):
            with np.load(f) as data:
                if 'obs' not in data:
                    print(f"Skipping {f}: Missing 'obs' key")
                    continue
                obs = data['obs']
                if len(obs) < self.sequence_length:
                    print(f"Skipping {f}: Not enough data points ({len(obs)} < {self.sequence_length})")
                    continue
                self._buffer.append({'obs': obs})
                self._cum_size.append(self._cum_size[-1] + len(obs) - self.sequence_length)

    def __len__(self):
        return self._cum_size[-1] if len(self._cum_size) > 1 else 0

    def __getitem__(self, idx):
        file_index = bisect(self._cum_size, idx) - 1
        seq_index = idx - self._cum_size[file_index]
        data = self._buffer[file_index]

        input_seq = data['obs'][seq_index: seq_index + self.sequence_length - 1]
        target_seq = data['obs'][seq_index + 1: seq_index + self.sequence_length]

        return torch.tensor(input_seq, dtype=torch.float32), torch.tensor(target_seq, dtype=torch.float32)
