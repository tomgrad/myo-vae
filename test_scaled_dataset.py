import pickle
import numpy as np
import torch
from torch.utils.data import DataLoader
import torch.nn.functional as F

pkl = 'data/ds_torord_tt.pkl'
with open(pkl, 'rb') as f:
    npdata = pickle.load(f).astype(np.float32)

class ScaledDataset(torch.utils.data.Dataset):
    def __init__(self, arr, pad=6, scale_range=(0.7,1.2), device=None):
        self.arr = arr
        self.pad = pad
        self.scale_min, self.scale_max = scale_range
        self.device = device
    def __len__(self):
        return len(self.arr)
    def __getitem__(self, idx):
        x = torch.from_numpy(self.arr[idx]).unsqueeze(0).float()
        x = F.pad(x, (0, self.pad), 'constant', 0)
        scale = float(np.random.uniform(self.scale_min, self.scale_max))
        x = x * scale
        if self.device:
            x = x.to(self.device)
        return x

if __name__ == '__main__':
    ds = ScaledDataset(npdata, pad=6, scale_range=(0.7,1.2), device=None)
    dl = DataLoader(ds, batch_size=8, shuffle=False)
    batch = next(iter(dl))
    print('batch shape:', batch.shape)
    print('sample min/max (first example):', batch[0].min().item(), batch[0].max().item())
