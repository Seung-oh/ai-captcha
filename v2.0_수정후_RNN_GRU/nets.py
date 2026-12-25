"""PyTorch(GPU) 이미지 모델: CNN + RNN 계열.

넘파이 CNN(cnn.py)과 같은 함수(fit / features_and_proba / save / load)를 갖추고 있어서
train.py, solver.py 가 어느 쪽이든 똑같이 쓴다.

    arch        구조
    ---------   -------------------------------------------------------------
    cnn         넘파이로 직접 구현한 CNN (cnn.py) — 원리 설명용
    torch-cnn   cnn 과 같은 층 구성을 PyTorch로 옮긴 것 — 속도 비교용
    deep-cnn    더 깊은 CNN(잔차 연결 + 배치 정규화), RNN 없음 — RNN 효과 비교용
    rnn         deep-cnn + 양방향 기본 RNN
    gru         deep-cnn + 양방향 GRU
    lstm        deep-cnn + 양방향 LSTM

RNN이 사진을 읽는 방법: CNN이 만든 8x8 특징맵을 '순서가 있는 데이터'로 본다.
    1) 각 행을 왼쪽↔오른쪽 양방향으로 읽고,  2) 그 결과의 각 열을 위↔아래 양방향으로 읽는다.
그러면 모든 칸이 사진 전체의 문맥(바퀴 옆에 손잡이가 있다 등)을 담게 된다.
"""
import importlib.util
import time

import numpy as np

from cnn import CNN

NUMPY_ARCH = "cnn"
RNN_ARCHS = ("rnn", "gru", "lstm")
TORCH_ARCHS = ("torch-cnn", "deep-cnn") + RNN_ARCHS
ARCHS = (NUMPY_ARCH,) + TORCH_ARCHS
ARCH_LABEL = {"cnn": "CNN (numpy)", "torch-cnn": "CNN (PyTorch)", "deep-cnn": "깊은 CNN",
              "rnn": "CNN+RNN", "gru": "CNN+GRU", "lstm": "CNN+LSTM"}
INSTALL_HINT = "PyTorch가 필요합니다:  py -m pip install -r requirements-torch.txt"


def torch_available():
    return importlib.util.find_spec("torch") is not None


def default_arch():
    return "gru" if torch_available() else NUMPY_ARCH


def file_arch(path):
    """저장된 cnn.npz 의 모델 종류. 표시가 없으면 예전 넘파이 CNN이다."""
    with np.load(path) as f:
        return str(f["arch"]) if "arch" in f.files else NUMPY_ARCH


def create_net(arch, n_classes, seed=0):
    if arch == NUMPY_ARCH:
        return CNN(n_classes, seed=seed)
    return TorchNet(arch, n_classes, seed=seed)


def load_net(path):
    return CNN.load(path) if file_arch(path) == NUMPY_ARCH else TorchNet.load(path)


def _import_torch():
    if not torch_available():
        raise RuntimeError(INSTALL_HINT)
    import torch
    return torch


def _build_modules(arch, n_classes):
    torch = _import_torch()
    from torch import nn

    if arch == "torch-cnn":  # cnn.py 의 CNN.layers 와 같은 구성
        body = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Flatten(), nn.Linear(64 * 4 * 4, 256), nn.ReLU())
        return nn.ModuleDict({"body": body, "head": nn.Sequential(nn.Dropout(0.4), nn.Linear(256, n_classes))})

    def conv(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU())

    class Residual(nn.Module):
        """출력 = 입력 + 합성곱 결과. 층이 깊어져도 기울기가 잘 전달된다."""

        def __init__(self, c):
            super().__init__()
            self.f = nn.Sequential(conv(c, c), conv(c, c))

        def forward(self, x):
            return x + self.f(x)

    class SweepRNN(nn.Module):
        """특징맵을 행 방향, 열 방향으로 차례로 읽는 양방향 RNN."""

        def __init__(self, c, hidden):
            super().__init__()
            cell = {"rnn": nn.RNN, "gru": nn.GRU, "lstm": nn.LSTM}[arch]
            self.row = cell(c, hidden, batch_first=True, bidirectional=True)
            self.col = cell(2 * hidden, hidden, batch_first=True, bidirectional=True)
            self.norm = nn.LayerNorm(2 * hidden)

        def forward(self, x):
            N, C, H, W = x.shape
            seq = x.permute(0, 2, 3, 1).reshape(N * H, W, C)               # 행마다 길이 W인 순서
            h = self.row(seq)[0].reshape(N, H, W, -1)
            h = self.col(h.transpose(1, 2).reshape(N * W, H, -1))[0]        # 열마다 길이 H인 순서
            h = self.norm(h).reshape(N, W, H, -1).permute(0, 3, 2, 1)
            return x + h                                                    # CNN 특징에 문맥을 더한다

    class Pool(nn.Module):
        def forward(self, x):
            return torch.cat([x.amax((2, 3)), x.mean((2, 3))], 1)

    layers = [conv(3, 32), nn.MaxPool2d(2), conv(32, 64), Residual(64),     # 32 -> 16
              conv(64, 128), nn.MaxPool2d(2), Residual(128)]                # 16 -> 8
    if arch in RNN_ARCHS:
        layers.append(SweepRNN(128, 64))
    layers += [Pool(), nn.Linear(256, 256), nn.ReLU()]
    return nn.ModuleDict({"body": nn.Sequential(*layers),
                          "head": nn.Sequential(nn.Dropout(0.4), nn.Linear(256, n_classes))})


def augment_gpu(x, bg, gen):
    """data.augment_batch 와 같은 종류의 증강을 GPU에서 배치 전체에 한 번에 적용한다.
    x: (N,3,32,32) 0~1,  bg: 배경 사진 같은 형식.  40% 일부 확대, 25% 배경 위에 작게, 좌우 반전, 밝기."""
    import torch
    import torch.nn.functional as F
    N, dev = len(x), x.device

    def U(lo, hi, *shape):
        return torch.rand(shape or (N,), device=dev, generator=gen) * (hi - lo) + lo

    r = U(0, 1)
    zoom, paste = r < 0.4, (r >= 0.4) & (r < 0.65)
    # 출력 좌표 -> 입력 좌표 배율: 확대는 1보다 작고, 배경 위에 작게 붙이기는 1보다 크다
    size = torch.where(zoom, U(22, 32) / 32, torch.where(paste, 32 / U(18, 30), torch.ones(N, device=dev)))
    room = (1 - size).abs()
    flip = torch.where(U(0, 1) < 0.5, -1.0, 1.0)
    theta = torch.zeros(N, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1] = size * flip, size
    theta[:, 0, 2], theta[:, 1, 2] = U(-1, 1) * room, U(-1, 1) * room
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    out = F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    if len(bg):
        inside = (grid.abs() <= 1).all(-1)[:, None]
        b = bg[torch.randint(len(bg), (N,), device=dev, generator=gen)]
        th = torch.zeros(N, 2, 3, device=dev)
        s = U(10, 18) / 32
        th[:, 0, 0] = th[:, 1, 1] = s
        th[:, 0, 2], th[:, 1, 2] = U(-1, 1) * (1 - s), U(-1, 1) * (1 - s)
        b = F.grid_sample(b, F.affine_grid(th, x.shape, align_corners=False), mode="bilinear",
                          padding_mode="border", align_corners=False)
        out = torch.where(inside | ~paste[:, None, None, None], out, b)
    out = out * U(0.8, 1.2)[:, None, None, None] + U(-20, 20)[:, None, None, None] / 255
    return out.clamp(0, 1)


class TorchNet:
    def __init__(self, arch, n_classes, seed=0, device=None):
        torch = _import_torch()
        if arch not in TORCH_ARCHS:
            raise ValueError(f"알 수 없는 모델 종류: {arch}  (가능: {', '.join(ARCHS)})")
        self.torch, self.arch, self.n_classes, self.seed = torch, arch, n_classes, seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        self.net = _build_modules(arch, n_classes).to(self.device)
        self.mean, self.std = np.zeros(3, np.float32), np.ones(3, np.float32)

    def device_name(self):
        if self.device.type == "cuda":
            return f"GPU ({self.torch.cuda.get_device_name(self.device)})"
        return "CPU (PyTorch)"

    # ----- 전처리 / 추론 -----
    def _to_device(self, imgs):
        t = self.torch.from_numpy(np.ascontiguousarray(imgs)).to(self.device)
        return t.permute(0, 3, 1, 2).float() / 255

    def _normalize(self, x):
        t = self.torch
        return (x - t.tensor(self.mean, device=self.device)[:, None, None]) / \
            t.tensor(self.std, device=self.device)[:, None, None]

    def features_and_proba(self, imgs, batch=1024):
        feats, probs = [], []
        self.net.eval()
        with self.torch.inference_mode():
            for i in range(0, len(imgs), batch):
                f = self.net["body"](self._normalize(self._to_device(imgs[i:i + batch])))
                feats.append(f.cpu().numpy())
                probs.append(self.net["head"](f).softmax(1).cpu().numpy())
        return np.concatenate(feats), np.concatenate(probs)

    def predict_proba(self, imgs):
        return self.features_and_proba(imgs)[1]

    # ----- 학습 -----
    def fit(self, X, y, X_val, y_val, epochs=20, batch_size=64, lr=1e-3, weight_decay=0.05,
            backgrounds=None, log=print, on_batch=None, on_epoch=None, seed=None):
        torch = self.torch
        import torch.nn.functional as F
        cuda = self.device.type == "cuda"
        flat = X.reshape(-1, 3).astype(np.float32) / 255
        self.mean, self.std = flat.mean(0), flat.std(0)
        seed = self.seed if seed is None else seed
        torch.manual_seed(seed)
        gen = torch.Generator(self.device).manual_seed(seed)
        # 데이터 전체를 한 번만 GPU에 올려 두고 배치마다 꺼내 쓴다 (CPU→GPU 복사 대기 제거)
        Xt, yt = self._to_device(X), torch.from_numpy(np.asarray(y)).long().to(self.device)
        bg = self._to_device(backgrounds) if backgrounds is not None and len(backgrounds) else Xt[:0]
        n = len(X)
        n_batches = (n + batch_size - 1) // batch_size
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * n_batches, pct_start=0.2)
        for ep in range(epochs):
            t0 = time.time()
            self.net.train()
            order = torch.randperm(n, device=self.device, generator=gen)
            tot_loss = correct = 0.0
            for bi in range(n_batches):
                idx = order[bi * batch_size:(bi + 1) * batch_size]
                xb, yb = self._normalize(augment_gpu(Xt[idx], bg, gen)), yt[idx]
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                    logits = self.net["head"](self.net["body"](xb))
                logits = logits.float()
                loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)  # RNN의 기울기 폭주 방지
                opt.step()
                sched.step()
                batch_loss = loss.item()
                tot_loss += batch_loss * len(idx)
                correct += (logits.argmax(1) == yb).sum().item()
                if on_batch:
                    on_batch(ep + 1, bi + 1, n_batches, batch_loss)
            val_acc = float((self.predict_proba(X_val).argmax(1) == y_val).mean())
            sec = time.time() - t0
            log(f"  [{ARCH_LABEL[self.arch]}] epoch {ep + 1:2d}/{epochs}  loss {tot_loss / n:.3f}  "
                f"train acc {correct / n:.3f}  val acc {val_acc:.3f}  ({sec:.1f}s)")
            if on_epoch:
                on_epoch({"epoch": ep + 1, "epochs": epochs, "loss": tot_loss / n, "train_acc": correct / n,
                          "val_acc": val_acc, "lr": float(sched.get_last_lr()[0]), "seconds": sec})
        return self

    # ----- 저장 / 불러오기 (넘파이 모델과 같은 cnn.npz 파일에 가중치 배열만 저장) -----
    def save(self, path):
        arrs = {"arch": np.array(self.arch), "n_classes": np.array(self.n_classes),
                "mean": self.mean, "std": self.std}
        for k, v in self.net.state_dict().items():
            arrs["net." + k] = v.cpu().numpy()
        np.savez(path, **arrs)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            m = cls(str(f["arch"]), int(f["n_classes"]))
            m.mean, m.std = f["mean"], f["std"]
            m.net.load_state_dict({k[4:]: m.torch.from_numpy(np.array(f[k])) for k in f.files
                                   if k.startswith("net.")})
        m.net.eval()
        return m
