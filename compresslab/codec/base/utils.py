import struct
from pathlib import Path
from typing import Tuple

import torch
import torch.nn.functional as F


def write_uchars(fd, values, fmt=">{:d}B"):
    fd.write(struct.pack(fmt.format(len(values)), *values))
    return len(values) * 1


def write_uints(fd, values, fmt=">{:d}I"):
    fd.write(struct.pack(fmt.format(len(values)), *values))
    return len(values) * 4


def read_uints(fd, n, fmt=">{:d}I"):
    sz = struct.calcsize("I")
    return struct.unpack(fmt.format(n), fd.read(n * sz))


def read_uchars(fd, n, fmt=">{:d}B"):
    sz = struct.calcsize("B")
    return struct.unpack(fmt.format(n), fd.read(n * sz))


def write_bytes(fd, values, fmt=">{:d}s"):
    if len(values) == 0:
        return
    fd.write(struct.pack(fmt.format(len(values)), values))
    return len(values) * 1


def read_bytes(fd, n, fmt=">{:d}s"):
    sz = struct.calcsize("s")
    return struct.unpack(fmt.format(n), fd.read(n * sz))[0]


def read_body(fd):
    lstrings = []
    shape = read_uints(fd, 2)
    n_strings = read_uints(fd, 1)[0]
    for _ in range(n_strings):
        s = read_bytes(fd, read_uints(fd, 1)[0])
        lstrings.append([s])

    return {"strings": lstrings, "shape": shape}


def write_body(fd, shape, out_strings):
    bytes_cnt = 0
    bytes_cnt = write_uints(fd, (shape[0], shape[1], len(out_strings)))
    for s in out_strings:
        bytes_cnt += write_uints(fd, (len(s[0]),))
        bytes_cnt += write_bytes(fd, s[0])
    return bytes_cnt


def filesize(filepath: str) -> int:
    if not Path(filepath).is_file():
        raise ValueError(f'Invalid file "{filepath}".')
    return Path(filepath).stat().st_size


def pad_to_multiple(
    x: torch.Tensor,
    multiple: int = 64,
    mode: str = "replicate",
) -> Tuple[torch.Tensor, Tuple[int, int, int, int]]:
    """Pad a 4D tensor ``(B, C, H, W)`` so that ``H`` and ``W`` are divisible by ``multiple``.

    Returns ``(x_padded, (pad_left, pad_right, pad_top, pad_bottom))``.
    If already divisible (or ``multiple <= 1``), returns ``(x, (0, 0, 0, 0))`` with zero copy.
    """
    if multiple <= 1:
        return x, (0, 0, 0, 0)

    h, w = x.shape[-2], x.shape[-1]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h == 0 and pad_w == 0:
        return x, (0, 0, 0, 0)

    pad_top = pad_h // 2
    pad_bottom = pad_h - pad_top
    pad_left = pad_w // 2
    pad_right = pad_w - pad_left
    padding = (pad_left, pad_right, pad_top, pad_bottom)
    return F.pad(x, padding, mode=mode), padding


def unpad(x: torch.Tensor, padding: Tuple[int, int, int, int]) -> torch.Tensor:
    """Remove ``(pad_left, pad_right, pad_top, pad_bottom)`` from a 4D tensor ``(B, C, H, W)``."""
    pad_left, pad_right, pad_top, pad_bottom = padding
    if pad_left == 0 and pad_right == 0 and pad_top == 0 and pad_bottom == 0:
        return x
    h, w = x.shape[-2], x.shape[-1]
    return x[..., pad_top : h - pad_bottom, pad_left : w - pad_right]