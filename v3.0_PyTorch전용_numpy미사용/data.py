"""데이터 준비 (넘파이 없이): CIFAR-100에서 CAPTCHA용 클래스를 골라 학습/검증/문제용으로 나눈다.

CIFAR-100 파일 안에는 넘파이 배열이 들어 있다. 넘파이를 불러오는 대신, 배열의 원본 바이트만 꺼내
torch 텐서로 바꾸는 작은 해석기(_CifarUnpickler)를 쓴다.

직접 모은 사진을 쓰고 싶으면 다음처럼 폴더를 만들고 train.py --data custom 으로 실행한다.
    dataset/
        오토바이/  *.jpg, *.png ...
        자전거/    ...
        _background/   (선택) 4x4 장면의 배경으로 쓸 사진
"""
import json
import pickle
import random
import sys
import tarfile
import urllib.request
from pathlib import Path

import torch
from PIL import Image

from imaging import to_tensor

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
CIFAR_TAR = DATA_DIR / "cifar-100-python.tar.gz"
CIFAR_CACHE = DATA_DIR / "captcha_cifar100.pt"
SPLIT_FILE = BASE / "split.json"  # 검증용/문제용 사진 번호 (v1.0, v2.0과 같은 분할)

# (CIFAR-100 영어 이름, 문제에 표시할 한국어 이름)
CLASSES = [
    ("motorcycle", "오토바이"),
    ("bicycle", "자전거"),
    ("bus", "버스"),
    ("pickup_truck", "트럭"),
    ("tractor", "트랙터"),
    ("train", "기차"),
    ("bridge", "다리"),
    ("palm_tree", "야자수"),
    ("mountain", "산"),
    ("skyscraper", "고층 건물"),
]
# 4x4 장면 문제의 배경으로만 쓰는 클래스 (분류 대상 아님)
BACKGROUND_CLASSES = ["road", "plain", "sea", "cloud"]

IMG = 32  # 모델 입력 크기 (32x32 RGB)


class _RawArray:
    """저장된 넘파이 배열에서 모양과 바이트만 꺼내 uint8 텐서로 만든다."""

    def __setstate__(self, state):
        _version, shape, _dtype, fortran, raw = state
        if fortran:
            raise ValueError("지원하지 않는 배열 순서입니다.")
        self.tensor = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(shape)


class _RawDtype:
    def __init__(self, name, *_):
        if name not in ("u1", b"u1"):
            raise ValueError(f"uint8 배열만 읽을 수 있습니다: {name}")

    def __setstate__(self, state):
        pass


class _CifarUnpickler(pickle.Unpickler):
    """배열에 필요한 세 이름만 허용한다. 그 밖의 이름은 거부하므로 파일 속 코드가 실행되지 않는다."""
    ALLOWED = {"_reconstruct": lambda *_: _RawArray(), "ndarray": _RawArray, "dtype": _RawDtype}

    def find_class(self, module, name):
        if module.split(".")[0] == "numpy" and name in self.ALLOWED:
            return self.ALLOWED[name]
        raise pickle.UnpicklingError(f"허용하지 않는 항목: {module}.{name}")


def _download(url, dst):
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")

    def hook(blocks, block_size, total):
        done = blocks * block_size
        if total > 0:
            pct = min(100, done * 100 // total)
            sys.stdout.write(f"\r  다운로드 중... {pct:3d}% ({done / 1e6:.0f}/{total / 1e6:.0f} MB)")
            sys.stdout.flush()

    print(f"CIFAR-100 데이터셋을 내려받습니다: {url}")
    urllib.request.urlretrieve(url, tmp, hook)
    tmp.replace(dst)
    print()


def _build_cifar100():
    if not CIFAR_TAR.exists():
        _download(CIFAR_URL, CIFAR_TAR)
    print("CIFAR-100 압축 파일을 읽는 중...")
    with tarfile.open(CIFAR_TAR) as tf:
        def load(name):
            return _CifarUnpickler(tf.extractfile(f"cifar-100-python/{name}"), encoding="bytes").load()
        meta, train, test = load("meta"), load("train"), load("test")

    names = [n.decode() for n in meta[b"fine_label_names"]]
    ids = [names.index(en) for en, _ in CLASSES]

    def pick(d, rows):
        flat = d[b"data"].tensor[torch.tensor(rows)]
        return flat.reshape(-1, 3, IMG, IMG).permute(0, 2, 3, 1).contiguous()

    def labels(d, rows):
        return torch.tensor([ids.index(d[b"fine_labels"][r]) for r in rows])

    train_rows = [r for r, v in enumerate(train[b"fine_labels"]) if v in ids]
    bg_ids = [names.index(n) for n in BACKGROUND_CLASSES]
    bg_rows = [r for r, v in enumerate(train[b"fine_labels"]) if v in bg_ids]
    split = json.loads(SPLIT_FILE.read_text(encoding="utf-8"))
    ds = {
        "X_train": pick(train, train_rows), "y_train": labels(train, train_rows),
        "X_val": pick(test, split["val"]), "y_val": labels(test, split["val"]),
        "X_pool": pick(test, split["pool"]), "y_pool": labels(test, split["pool"]),
        "backgrounds": pick(train, bg_rows),
        "class_en": [en for en, _ in CLASSES], "class_ko": [ko for _, ko in CLASSES],
    }
    torch.save(ds, CIFAR_CACHE)
    print(f"캐시 저장: {CIFAR_CACHE}")
    return ds


def _load_image(path, size=IMG):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)  # 가운데를 정사각형으로 자른 뒤 축소
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return to_tensor(im.resize((size, size), Image.BICUBIC))


def _procedural_backgrounds(n=200, seed=0):
    """배경 사진이 없을 때 쓰는 단순한 그라데이션+잡음 배경."""
    g = torch.Generator().manual_seed(seed)
    c1, c2 = torch.rand(2, n, 1, 1, 3, generator=g) * 160 + 60
    t = torch.linspace(0, 1, IMG)[None, :, None, None]
    img = c1 * (1 - t) + c2 * t + torch.randn(n, IMG, IMG, 3, generator=g) * 8
    return img.clamp(0, 255).to(torch.uint8)


def _build_custom(root):
    root = Path(root)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    class_dirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("_"))
    if len(class_dirs) < 2:
        raise SystemExit(f"{root} 안에 클래스 폴더가 2개 이상 필요합니다.")
    rng = random.Random(0)
    parts = {k: ([], []) for k in ("train", "val", "pool")}
    for c, d in enumerate(class_dirs):
        files = sorted(f for f in d.iterdir() if f.suffix.lower() in exts)
        if len(files) < 10:
            raise SystemExit(f"'{d.name}' 폴더의 사진이 너무 적습니다 ({len(files)}장, 최소 10장).")
        rng.shuffle(files)
        imgs = torch.stack([_load_image(f) for f in files])
        n_tr, n_va = int(len(imgs) * 0.7), int(len(imgs) * 0.15)
        for key, sl in (("train", slice(0, n_tr)), ("val", slice(n_tr, n_tr + n_va)),
                        ("pool", slice(n_tr + n_va, None))):
            parts[key][0].append(imgs[sl])
            parts[key][1].append(torch.full((len(imgs[sl]),), c))
    bg_dir = root / "_background"
    if bg_dir.is_dir():
        backgrounds = torch.stack([_load_image(f) for f in bg_dir.iterdir() if f.suffix.lower() in exts])
    else:
        backgrounds = _procedural_backgrounds()
    names = [d.name for d in class_dirs]
    ds = {"backgrounds": backgrounds, "class_en": names, "class_ko": names}
    for key, (xs, ys) in parts.items():
        ds[f"X_{key}"], ds[f"y_{key}"] = torch.cat(xs), torch.cat(ys)
    return ds


def load_dataset(source="cifar100", custom_dir=None):
    if source == "custom":
        return _build_custom(custom_dir or BASE / "dataset")
    if CIFAR_CACHE.exists():
        return torch.load(CIFAR_CACHE, weights_only=True)
    return _build_cifar100()
