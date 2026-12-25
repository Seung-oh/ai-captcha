"""넘파이만으로 구현한 CNN (합성곱 신경망).

구조: [Conv3x3-ReLU-MaxPool] x 3  ->  Dense(256)-ReLU-Dropout  ->  Dense(클래스 수)
- 순방향 패스: 입력 -> 은닉층 -> 출력 (6장 MLP의 순방향 패스와 같은 원리, 합성곱층이 앞에 붙음)
- 역방향 패스: 오차를 출력층에서 입력층 쪽으로 전파 (역전파)
- 학습: 경사하강법(Adam)으로 손실(교차 엔트로피)을 줄인다 (4장 경사하강법)
"""
import time

import numpy as np

F32 = np.float32


def im2col(x):
    """3x3 합성곱(패딩 1, 스트라이드 1)을 행렬곱 한 번으로 계산하기 위해 펼친다."""
    N, C, H, W = x.shape
    xp = np.pad(x, ((0, 0), (0, 0), (1, 1), (1, 1)))
    cols = np.empty((N, C, 3, 3, H, W), dtype=x.dtype)
    for i in range(3):
        for j in range(3):
            cols[:, :, i, j] = xp[:, :, i:i + H, j:j + W]
    return cols.transpose(0, 4, 5, 1, 2, 3).reshape(N * H * W, C * 9)


def col2im(dcols, shape):
    N, C, H, W = shape
    d = dcols.reshape(N, H, W, C, 3, 3).transpose(0, 3, 4, 5, 1, 2)
    dxp = np.zeros((N, C, H + 2, W + 2), dtype=dcols.dtype)
    for i in range(3):
        for j in range(3):
            dxp[:, :, i:i + H, j:j + W] += d[:, :, i, j]
    return dxp[:, :, 1:-1, 1:-1]


class Layer:
    def __init__(self):
        self.p, self.g = {}, {}

    def forward(self, x, train):
        raise NotImplementedError

    def backward(self, d):
        raise NotImplementedError


class Conv2D(Layer):
    def __init__(self, cin, cout, rng):
        super().__init__()
        self.p["W"] = (rng.standard_normal((cout, cin, 3, 3)) * np.sqrt(2.0 / (cin * 9))).astype(F32)
        self.p["b"] = np.zeros(cout, F32)

    def forward(self, x, train):
        N, C, H, W = x.shape
        cols = im2col(x)
        if train:
            self.cols, self.shape = cols, x.shape
        F = self.p["W"].shape[0]
        out = cols @ self.p["W"].reshape(F, -1).T + self.p["b"]
        return out.reshape(N, H, W, F).transpose(0, 3, 1, 2)

    def backward(self, d):
        F = d.shape[1]
        dr = d.transpose(0, 2, 3, 1).reshape(-1, F)
        self.g["W"] = (dr.T @ self.cols).reshape(self.p["W"].shape)
        self.g["b"] = dr.sum(0)
        return col2im(dr @ self.p["W"].reshape(F, -1), self.shape)


class ReLU(Layer):
    def forward(self, x, train):
        mask = x > 0
        if train:
            self.mask = mask
        return x * mask

    def backward(self, d):
        return d * self.mask


class MaxPool2(Layer):
    def forward(self, x, train):
        N, C, H, W = x.shape
        xr = x.reshape(N, C, H // 2, 2, W // 2, 2)
        out = xr.max(axis=(3, 5))
        if train:
            self.mask = xr == out[:, :, :, None, :, None]
            self.shape = x.shape
        return out

    def backward(self, d):
        return (self.mask * d[:, :, :, None, :, None]).reshape(self.shape)


class Flatten(Layer):
    def forward(self, x, train):
        self.shape = x.shape
        return x.reshape(len(x), -1)

    def backward(self, d):
        return d.reshape(self.shape)


class Dense(Layer):
    def __init__(self, nin, nout, rng):
        super().__init__()
        self.p["W"] = (rng.standard_normal((nin, nout)) * np.sqrt(2.0 / nin)).astype(F32)
        self.p["b"] = np.zeros(nout, F32)

    def forward(self, x, train):
        if train:
            self.x = x
        return x @ self.p["W"] + self.p["b"]

    def backward(self, d):
        self.g["W"] = self.x.T @ d
        self.g["b"] = d.sum(0)
        return d @ self.p["W"].T


class Dropout(Layer):
    def __init__(self, rate, rng):
        super().__init__()
        self.rate, self.rng = rate, rng

    def forward(self, x, train):
        if not train:
            return x
        self.mask = (self.rng.random(x.shape) >= self.rate).astype(F32) / (1 - self.rate)
        return x * self.mask

    def backward(self, d):
        return d * self.mask


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


class CNN:
    FEATURE_END = 12  # layers[:12] 까지가 특징 추출기 (Dense(256)+ReLU 출력 = SVM 입력)

    def __init__(self, n_classes, seed=0):
        self.rng = np.random.default_rng(seed)
        r = self.rng
        self.n_classes = n_classes
        self.layers = [
            Conv2D(3, 32, r), ReLU(), MaxPool2(),     # 32x32 -> 16x16
            Conv2D(32, 64, r), ReLU(), MaxPool2(),    # 16x16 -> 8x8
            Conv2D(64, 64, r), ReLU(), MaxPool2(),    # 8x8   -> 4x4
            Flatten(), Dense(64 * 4 * 4, 256, r), ReLU(),
            Dropout(0.4, r), Dense(256, n_classes, r),
        ]
        self.mean = np.zeros(3, F32)
        self.std = np.ones(3, F32)

    # ----- 전처리 / 추론 -----
    def preprocess(self, imgs):
        x = (imgs.astype(F32) / 255.0 - self.mean) / self.std
        return x.transpose(0, 3, 1, 2)

    def _run(self, x, layers, train=False):
        for layer in layers:
            x = layer.forward(x, train)
        return x

    def features_and_proba(self, imgs, batch=256):
        feats, probs = [], []
        for i in range(0, len(imgs), batch):
            x = self.preprocess(imgs[i:i + batch])
            f = self._run(x, self.layers[:self.FEATURE_END])
            logits = self._run(f, self.layers[self.FEATURE_END:])
            feats.append(f)
            probs.append(softmax(logits))
        return np.concatenate(feats), np.concatenate(probs)

    def predict_proba(self, imgs):
        return self.features_and_proba(imgs)[1]

    # ----- 학습 -----
    def fit(self, X, y, X_val, y_val, epochs=20, batch_size=64, lr=1e-3,
            weight_decay=5e-4, augment=None, log=print, on_batch=None, on_epoch=None):
        """on_batch(epoch, batch, n_batches, batch_loss), on_epoch(dict): 학습 화면(train_gui.py)용 진행 알림."""
        self.mean = (X.reshape(-1, 3).astype(F32) / 255.0).mean(0)
        self.std = (X.reshape(-1, 3).astype(F32) / 255.0).std(0)
        params = [(layer, k) for layer in self.layers for k in layer.p]
        m = {id_: np.zeros_like(l.p[k]) for id_, (l, k) in enumerate(params)}
        v = {id_: np.zeros_like(l.p[k]) for id_, (l, k) in enumerate(params)}
        b1, b2, eps, t = 0.9, 0.999, 1e-8, 0
        n = len(X)
        n_batches = (n + batch_size - 1) // batch_size
        for ep in range(epochs):
            t0 = time.time()
            cur_lr = lr * 0.5 * (1 + np.cos(np.pi * ep / epochs))  # 코사인 학습률 감소
            order = self.rng.permutation(n)
            tot_loss, correct = 0.0, 0
            for bi, s in enumerate(range(0, n, batch_size)):
                idx = order[s:s + batch_size]
                xb = X[idx] if augment is None else augment(X[idx])
                yb = y[idx]
                # 순방향 패스
                logits = self._run(self.preprocess(xb), self.layers, train=True)
                p = softmax(logits)
                batch_loss = -np.log(p[np.arange(len(yb)), yb] + 1e-9).sum()
                tot_loss += batch_loss
                correct += (p.argmax(1) == yb).sum()
                # 오차 계산 후 역방향 패스
                d = p.copy()
                d[np.arange(len(yb)), yb] -= 1
                d /= len(yb)
                for layer in reversed(self.layers):
                    d = layer.backward(d)
                # 경사하강법(Adam) 가중치 갱신
                t += 1
                for id_, (layer, k) in enumerate(params):
                    g = layer.g[k]
                    if k == "W":
                        g = g + weight_decay * layer.p[k]
                    m[id_] = b1 * m[id_] + (1 - b1) * g
                    v[id_] = b2 * v[id_] + (1 - b2) * g * g
                    mh = m[id_] / (1 - b1 ** t)
                    vh = v[id_] / (1 - b2 ** t)
                    layer.p[k] -= (cur_lr * mh / (np.sqrt(vh) + eps)).astype(F32)
                if on_batch:
                    on_batch(ep + 1, bi + 1, n_batches, float(batch_loss / len(yb)))
            val_acc = (self.predict_proba(X_val).argmax(1) == y_val).mean()
            log(f"  [CNN] epoch {ep + 1:2d}/{epochs}  loss {tot_loss / n:.3f}  "
                f"train acc {correct / n:.3f}  val acc {val_acc:.3f}  ({time.time() - t0:.1f}s)")
            if on_epoch:
                on_epoch({"epoch": ep + 1, "epochs": epochs, "loss": float(tot_loss / n),
                          "train_acc": float(correct / n), "val_acc": float(val_acc),
                          "lr": float(cur_lr), "seconds": time.time() - t0})
        return self

    # ----- 저장 / 불러오기 -----
    def save(self, path):
        arrs = {"n_classes": np.array(self.n_classes), "mean": self.mean, "std": self.std}
        for i, layer in enumerate(self.layers):
            for k, val in layer.p.items():
                arrs[f"{i}_{k}"] = val
        np.savez(path, **arrs)

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            model = cls(int(f["n_classes"]))
            model.mean, model.std = f["mean"], f["std"]
            for i, layer in enumerate(model.layers):
                for k in layer.p:
                    layer.p[k] = f[f"{i}_{k}"]
        return model
