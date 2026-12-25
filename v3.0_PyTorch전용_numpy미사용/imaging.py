"""PIL 사진 ↔ torch 텐서 변환 (넘파이 없이).

사진 한 장은 (높이, 너비, 3) 모양의 uint8 텐서로 다룬다.
"""
import ctypes

import torch
from PIL import Image


def to_tensor(im):
    """PIL RGB 사진 → uint8 텐서. PIL이 준 바이트를 그대로 텐서로 읽는다."""
    return torch.frombuffer(bytearray(im.tobytes()), dtype=torch.uint8).reshape(im.height, im.width, 3)


def to_image(t):
    """uint8 텐서 → PIL RGB 사진. 텐서 메모리를 바이트로 복사해 PIL에 넘긴다."""
    t = t.detach().cpu().contiguous()
    return Image.frombytes("RGB", (t.shape[1], t.shape[0]), ctypes.string_at(t.data_ptr(), t.numel()))
