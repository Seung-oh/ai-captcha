"""PyTorch 이미지 모델: CNN 과 CNN + RNN 계열 (넘파이 없이).

    arch       구조
    --------   -------------------------------------------------------------
    cnn        v1.0 넘파이 CNN과 같은 층 구성
    deep-cnn   더 깊은 CNN(잔차 연결 + 배치 정규화), RNN 없음 — RNN 효과 비교용
    rnn        deep-cnn + 양방향 기본 RNN
    gru        deep-cnn + 양방향 GRU
    lstm       deep-cnn + 양방향 LSTM

RNN이 사진을 읽는 방법: CNN이 만든 8x8 특징맵을 '순서가 있는 데이터'로 본다.
    1) 각 행을 왼쪽↔오른쪽 양방향으로 읽고,  2) 그 결과의 각 열을 위↔아래 양방향으로 읽는다.
"""
import time

import torch
import torch.nn.functional as F
from torch import nn

from archs import ARCH_LABEL, ARCHS, RNN_ARCHS

SYNC_EVERY = 8  # 이 배치 수마다 한 번만 GPU 결과를 읽는다 (매번 읽으면 GPU가 쉬게 된다)


def _build_modules(arch, n_classes):
    if arch == "cnn":  # v1.0 넘파이 CNN과 같은 구성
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
    """데이터 증강을 GPU에서 배치 전체에 한 번에 적용한다.
    x: (N,3,32,32) 0~1,  bg: 배경 사진 같은 형식.  40% 일부 확대, 25% 배경 위에 작게, 좌우 반전, 밝기."""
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
        if arch not in ARCHS:
            raise ValueError(f"알 수 없는 모델 종류: {arch}  (가능: {', '.join(ARCHS)})")
        self.arch, self.n_classes, self.seed = arch, n_classes, seed
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        torch.manual_seed(seed)
        self.net = _build_modules(arch, n_classes).to(self.device)
        self.mean = torch.zeros(3, 1, 1, device=self.device)
        self.std = torch.ones(3, 1, 1, device=self.device)

    def device_name(self):
        if self.device.type == "cuda":
            return f"GPU ({torch.cuda.get_device_name(self.device)})"
        return "CPU"

    # ----- 전처리 / 추론 -----
    def to_float(self, imgs):
        """uint8 사진 (N, 높이, 너비, 3) → 0~1 실수 (N, 3, 높이, 너비). 이미 바꾼 것은 그대로 둔다."""
        imgs = imgs.to(self.device)
        return imgs.permute(0, 3, 1, 2).float() / 255 if imgs.dtype == torch.uint8 else imgs

    @torch.inference_mode()
    def features_and_proba(self, imgs, batch=2048):
        """→ (특징 (N,256), 확률 (N,클래스 수)). 결과도 같은 장치의 텐서."""
        self.net.eval()
        feats, probs = [], []
        for part in imgs.split(batch):
            f = self.net["body"]((self.to_float(part) - self.mean) / self.std)
            feats.append(f)
            probs.append(self.net["head"](f).softmax(1))
        return torch.cat(feats), torch.cat(probs)

    def accuracy(self, X, y):
        return (self.features_and_proba(X)[1].argmax(1) == y.to(self.device)).float().mean().item()

    # ----- 학습 -----
    def fit(self, X, y, X_val, y_val, epochs=20, batch_size=64, lr=1e-3, weight_decay=0.05,
            backgrounds=None, log=print, on_batch=None, on_epoch=None, seed=None):
        """on_batch(epoch, batch, n_batches, batch_loss), on_epoch(dict): 학습 화면(train_gui.py)용 진행 알림."""
        cuda = self.device.type == "cuda"
        seed = self.seed if seed is None else seed
        torch.manual_seed(seed)
        gen = torch.Generator(self.device).manual_seed(seed)
        # 데이터 전체를 한 번만 GPU에 올려 두고 배치마다 꺼내 쓴다
        Xt, yt, Xv = self.to_float(X), y.to(self.device), self.to_float(X_val)
        bg = self.to_float(backgrounds) if backgrounds is not None and len(backgrounds) else Xt[:0]
        self.mean = Xt.mean((0, 2, 3))[:, None, None]
        self.std = Xt.std((0, 2, 3), unbiased=False)[:, None, None]
        n = len(Xt)
        n_batches = (n + batch_size - 1) // batch_size
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr, weight_decay=weight_decay, fused=cuda)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * n_batches, pct_start=0.2)
        for ep in range(epochs):
            t0 = time.time()
            self.net.train()
            order = torch.randperm(n, device=self.device, generator=gen)
            tot_loss, waiting = 0.0, []
            correct = torch.zeros((), device=self.device)
            for bi, idx in enumerate(order.split(batch_size)):
                xb, yb = (augment_gpu(Xt[idx], bg, gen) - self.mean) / self.std, yt[idx]
                with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=cuda):
                    logits = self.net["head"](self.net["body"](xb))
                logits = logits.float()
                loss = F.cross_entropy(logits, yb, label_smoothing=0.05)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)  # RNN의 기울기 폭주 방지
                opt.step()
                sched.step()
                correct += (logits.argmax(1) == yb).sum()
                waiting.append((bi, len(idx), loss.detach()))
                if len(waiting) == SYNC_EVERY or bi + 1 == n_batches:
                    for (b, size, _), v in zip(waiting, torch.stack([w[2] for w in waiting]).tolist()):
                        tot_loss += v * size
                        if on_batch:
                            on_batch(ep + 1, b + 1, n_batches, v)
                    waiting = []
            train_acc, val_acc = correct.item() / n, self.accuracy(Xv, y_val)
            sec = time.time() - t0
            log(f"  [{ARCH_LABEL[self.arch]}] epoch {ep + 1:2d}/{epochs}  loss {tot_loss / n:.3f}  "
                f"train acc {train_acc:.3f}  val acc {val_acc:.3f}  ({sec:.1f}s)")
            if on_epoch:
                on_epoch({"epoch": ep + 1, "epochs": epochs, "loss": tot_loss / n, "train_acc": train_acc,
                          "val_acc": val_acc, "lr": float(sched.get_last_lr()[0]), "seconds": sec})
        return self

    # ----- 저장 / 불러오기 -----
    def save(self, path):
        torch.save({"arch": self.arch, "n_classes": self.n_classes, "mean": self.mean.cpu(), "std": self.std.cpu(),
                    "net": {k: v.cpu() for k, v in self.net.state_dict().items()}}, path)

    @classmethod
    def load(cls, path, device=None):
        f = torch.load(path, map_location="cpu", weights_only=True)  # 숫자만 읽고 코드는 실행하지 않는다
        m = cls(f["arch"], f["n_classes"], device=device)
        m.mean, m.std = f["mean"].to(m.device), f["std"].to(m.device)
        m.net.load_state_dict(f["net"])
        m.net.eval()
        return m
