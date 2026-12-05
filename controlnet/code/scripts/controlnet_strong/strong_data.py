"""DataLoader dataset: reads a stored crop and builds one classical condition per (row, seed)."""
import os
import signal

import cv2
import torch
from torch.utils.data import Dataset

from conditions import make_condition


class Conditions(Dataset):
    def __init__(self, root, paths):
        self.root, self.paths = str(root), list(paths)

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, item):
        index, seed = item
        bgr = cv2.imread(os.path.join(self.root, self.paths[index]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"Cannot read {self.paths[index]}")
        cond, _ = make_condition(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), seed)
        return index, seed, torch.from_numpy(cond)


def worker_init(_):
    # The trainer handles SIGHUP/SIGTERM (saves resume.pt); workers must survive until it shuts them down.
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
