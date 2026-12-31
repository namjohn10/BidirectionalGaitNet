from itertools import islice
import os

import numpy as np


def save_motion_batches(records, directory, name, start_index=0):
    """Write ordered (motion, params) pairs, including the final partial batch."""
    records = iter(records)
    index = start_index
    while True:
        batch = list(islice(records, 4096))
        if not batch:
            return
        motions, params = zip(*batch)
        path = os.path.join(directory, f"{name}_{index}.npz")
        np.savez_compressed(path, motions=np.asarray(motions), params=np.asarray(params))
        index += 1
