"""데이터 준비: CIFAR-100에서 CAPTCHA용 클래스를 골라 학습/검증/문제용으로 나눈다.

직접 모은 사진을 쓰고 싶으면 다음처럼 폴더를 만들고 train.py --data custom 으로 실행한다.
    dataset/
        오토바이/  *.jpg, *.png ...
        자전거/    ...
        _background/   (선택) 4x4 장면의 배경으로 쓸 사진
"""
import pickle
import sys
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

BASE = Path(__file__).resolve().parent
DATA_DIR = BASE / "data"
CIFAR_URL = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
CIFAR_TAR = DATA_DIR / "cifar-100-python.tar.gz"
CIFAR_CACHE = DATA_DIR / "captcha_cifar100.npz"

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


def _to_nhwc(flat):
    return flat.reshape(-1, 3, IMG, IMG).transpose(0, 2, 3, 1).copy()


def _build_cifar100():
    if not CIFAR_TAR.exists():
        _download(CIFAR_URL, CIFAR_TAR)
    print("CIFAR-100 압축 파일을 읽는 중...")
    with tarfile.open(CIFAR_TAR) as tf:
        def load(name):
            return pickle.load(tf.extractfile(f"cifar-100-python/{name}"), encoding="bytes")
        meta, train, test = load("meta"), load("train"), load("test")

    names = [n.decode() for n in meta[b"fine_label_names"]]
    ids = [names.index(en) for en, _ in CLASSES]
    remap = {orig: new for new, orig in enumerate(ids)}

    def subset(d, wanted):
        y = np.array(d[b"fine_labels"])
        mask = np.isin(y, wanted)
        X = _to_nhwc(d[b"data"][mask])
        return X, y[mask]

    X_train, y_train = subset(train, ids)
    y_train = np.array([remap[v] for v in y_train])
    X_test, y_test = subset(test, ids)
    y_test = np.array([remap[v] for v in y_test])

    # 테스트 세트(클래스당 100장)를 절반씩 검증용 / CAPTCHA 문제용으로 나눈다.
    rng = np.random.default_rng(0)
    val_idx, pool_idx = [], []
    for c in range(len(CLASSES)):
        idx = rng.permutation(np.where(y_test == c)[0])
        val_idx += list(idx[: len(idx) // 2])
        pool_idx += list(idx[len(idx) // 2:])

    bg_ids = [names.index(n) for n in BACKGROUND_CLASSES]
    backgrounds, _ = subset(train, bg_ids)

    ds = dict(
        X_train=X_train, y_train=y_train,
        X_val=X_test[val_idx], y_val=y_test[val_idx],
        X_pool=X_test[pool_idx], y_pool=y_test[pool_idx],
        backgrounds=backgrounds,
        class_en=np.array([en for en, _ in CLASSES]),
        class_ko=np.array([ko for _, ko in CLASSES]),
    )
    np.savez_compressed(CIFAR_CACHE, **ds)
    print(f"캐시 저장: {CIFAR_CACHE}")
    return ds


def _load_image(path, size=IMG):
    im = Image.open(path).convert("RGB")
    w, h = im.size
    s = min(w, h)  # 가운데를 정사각형으로 자른 뒤 축소
    im = im.crop(((w - s) // 2, (h - s) // 2, (w - s) // 2 + s, (h - s) // 2 + s))
    return np.asarray(im.resize((size, size), Image.BICUBIC), dtype=np.uint8)


def _procedural_backgrounds(n=200, seed=0):
    """배경 사진이 없을 때 쓰는 단순한 그라데이션+잡음 배경."""
    rng = np.random.default_rng(seed)
    out = np.empty((n, IMG, IMG, 3), np.uint8)
    t = np.linspace(0, 1, IMG)[:, None, None]
    for i in range(n):
        c1, c2 = rng.uniform(60, 220, 3), rng.uniform(60, 220, 3)
        img = c1 * (1 - t) + c2 * t + rng.normal(0, 8, (IMG, IMG, 3))
        out[i] = np.clip(np.broadcast_to(img, (IMG, IMG, 3)), 0, 255)
    return out


def _build_custom(root):
    root = Path(root)
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    class_dirs = sorted(d for d in root.iterdir() if d.is_dir() and not d.name.startswith("_"))
    if len(class_dirs) < 2:
        raise SystemExit(f"{root} 안에 클래스 폴더가 2개 이상 필요합니다.")
    rng = np.random.default_rng(0)
    parts = {k: ([], []) for k in ("train", "val", "pool")}
    for c, d in enumerate(class_dirs):
        files = [f for f in d.iterdir() if f.suffix.lower() in exts]
        if len(files) < 10:
            raise SystemExit(f"'{d.name}' 폴더의 사진이 너무 적습니다 ({len(files)}장, 최소 10장).")
        imgs = np.stack([_load_image(f) for f in files])[rng.permutation(len(files))]
        n_tr, n_va = int(len(imgs) * 0.7), int(len(imgs) * 0.15)
        for key, sl in (("train", slice(0, n_tr)), ("val", slice(n_tr, n_tr + n_va)), ("pool", slice(n_tr + n_va, None))):
            parts[key][0].append(imgs[sl])
            parts[key][1].append(np.full(len(imgs[sl]), c))
    bg_dir = root / "_background"
    if bg_dir.is_dir():
        backgrounds = np.stack([_load_image(f) for f in bg_dir.iterdir() if f.suffix.lower() in exts])
    else:
        backgrounds = _procedural_backgrounds()
    names = [d.name for d in class_dirs]
    ds = {"backgrounds": backgrounds, "class_en": np.array(names), "class_ko": np.array(names)}
    for key, (xs, ys) in parts.items():
        ds[f"X_{key}"], ds[f"y_{key}"] = np.concatenate(xs), np.concatenate(ys)
    return ds


def load_dataset(source="cifar100", custom_dir=None):
    if source == "custom":
        return _build_custom(custom_dir or BASE / "dataset")
    if CIFAR_CACHE.exists():
        with np.load(CIFAR_CACHE) as f:
            return {k: f[k] for k in f.files}
    return _build_cifar100()


def augment_batch(imgs, rng, backgrounds=None):
    """학습용 데이터 증강: 확대/축소, 배경 위에 작게 붙이기, 좌우 반전, 밝기 변화.
    4x4 장면 문제에서 슬라이딩 윈도우로 잘라낸 조각도 잘 분류하도록 돕는다."""
    out = np.empty_like(imgs)
    for i, img in enumerate(imgs):
        im = Image.fromarray(img)
        r = rng.random()
        if r < 0.4:  # 일부만 확대 (물체 일부만 보이는 경우)
            s = int(rng.integers(22, IMG + 1))
            x0, y0 = rng.integers(0, IMG - s + 1, 2)
            im = im.crop((x0, y0, x0 + s, y0 + s)).resize((IMG, IMG), Image.BILINEAR)
        elif r < 0.65 and backgrounds is not None and len(backgrounds):  # 배경 위에 작게
            bg = Image.fromarray(backgrounds[rng.integers(len(backgrounds))])
            cs = int(rng.integers(10, 19))
            bx, by = rng.integers(0, IMG - cs + 1, 2)
            bg = bg.crop((bx, by, bx + cs, by + cs)).resize((IMG, IMG), Image.BICUBIC)
            s = int(rng.integers(18, 31))
            x0, y0 = rng.integers(0, IMG - s + 1, 2)
            bg.paste(im.resize((s, s), Image.BILINEAR), (int(x0), int(y0)))
            im = bg
        a = np.asarray(im, np.float32)
        if rng.random() < 0.5:
            a = a[:, ::-1]
        a = a * rng.uniform(0.8, 1.2) + rng.uniform(-20, 20)
        out[i] = np.clip(a, 0, 255).astype(np.uint8)
    return out
