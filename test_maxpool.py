import numpy as np

def maxpool(x, window):
    x = np.asarray(x)
    if x.ndim < 1:
        raise ValueError('input must have at least one dimension')
    if window <= 0:
        raise ValueError('window must be > 0')
    L = x.shape[-1]
    out_len = L // window
    if out_len == 0:
        out_shape = x.shape[:-1] + (0,)
        return np.empty(out_shape, dtype=x.dtype)
    truncated = x[..., :out_len * window]
    new_shape = truncated.shape[:-1] + (out_len, window)
    return truncated.reshape(new_shape).max(axis=-1)


if __name__ == '__main__':
    a = np.arange(10)
    print('1D input:', a, 'pool4->', maxpool(a, 4))
    b = np.arange(12).reshape(2, 6)
    print('2D input:\n', b, '\npool3->\n', maxpool(b, 3))
