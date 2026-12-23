"""NumPy arrays for `Client.query_np`. Importing this module needs NumPy."""

import numpy as np


def fixed(values, mask):
    """An array over the memory `values`, masked by `mask` unless that is None."""
    a = np.asarray(values)
    return a if mask is None else np.ma.MaskedArray(a, mask=np.asarray(mask), copy=False)


def objects(values):
    """An object array of the list `values`, whose items may be lists themselves."""
    return np.fromiter(values, dtype=object, count=len(values))
