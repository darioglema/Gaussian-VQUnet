import os
import scipy.io as sio
import numpy as np
import torch
from torch.utils.data import Dataset

def normalize_map(x, vmin, vmax):
    if x is None:
        return x
    
    if isinstance(vmin, torch.Tensor) and vmin.dim() == 1:
        vmin = vmin.view(-1,1,1,1)
    if isinstance(vmax, torch.Tensor) and vmax.dim() == 1:
        vmax = vmax.view(-1,1,1,1)
        
    return (x - vmin) / (vmax - vmin + 1e-8)

def denormalize_map(x, vmin, vmax):
    if x is None:
        return x
    
    if isinstance(vmin, torch.Tensor) and vmin.dim() == 1:
        vmin = vmin.view(-1,1,1,1)
        
    if isinstance(vmax, torch.Tensor) and vmax.dim() == 1:
        vmax = vmax.view(-1,1,1,1)
        
    return x * (vmax - vmin) + vmin

class InputTargetDataset(Dataset):
    def __init__(self, input_dir, target_dir):
        self.input_dir = input_dir
        self.target_dir = target_dir

        self.names = sorted([f for f in os.listdir(input_dir) if f.endswith(".mat")])
        assert len(self.names) > 0, "No .mat files found"

        self.inputs_raw = []
        self.targets_raw = []

        # Load data
        for name in self.names:
            x = self._load_mat(os.path.join(input_dir, name))
            y = self._load_mat(os.path.join(target_dir, name))

            self.inputs_raw.append(x)
            self.targets_raw.append(y)

        # Get global min/max
        all_inputs = np.concatenate([x.flatten() for x in self.inputs_raw])
        self.global_input_vmin = float(all_inputs.min())
        self.global_input_vmax = float(all_inputs.max())

        all_targets = np.concatenate([y.flatten() for y in self.targets_raw])
        self.global_target_vmin = float(all_targets.min())
        self.global_target_vmax = float(all_targets.max())

        # Normalize data
        self.inputs_norm = []
        self.targets_norm = []

        for x, y in zip(self.inputs_raw, self.targets_raw):
            x_norm = normalize_map(x, self.global_input_vmin, self.global_input_vmax)
            y_norm = normalize_map(y, self.global_target_vmin, self.global_target_vmax)

            self.inputs_norm.append(torch.from_numpy(x_norm).unsqueeze(0))
            self.targets_norm.append(torch.from_numpy(y_norm).unsqueeze(0))

        del self.inputs_raw
        del self.targets_raw

    def __len__(self):
        return len(self.names)

    def _load_mat(self, path):
        data = sio.loadmat(path)
        return data['Z'].astype(np.float32)

    def __getitem__(self, idx):
        return {
            "name": self.names[idx],
            "input": self.inputs_norm[idx],
            "target": self.targets_norm[idx],
        }