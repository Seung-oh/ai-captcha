"""행동 분석 GRU: 문제를 푸는 동안의 마우스 움직임을 순서대로 읽어 사람인지 매크로인지 판별한다.

    py behavior.py             # 학습 + 평가 + models/behavior.npz 저장
    py app.py --collect human  # 직접 푼 궤적을 data/behavior/ 에 모으기 → 다음 학습에 자동으로 포함

이벤트 하나 = (x, y, t, click).  x, y 는 문제 격자 크기를 1로 본 좌표, t 는 초, click 은 0/1.

주의: 기본 학습 데이터는 아래 함수들이 만들어 낸 '합성' 궤적이다. 여기서 나온 정확도는 합성 데이터 기준이며,
실제 사람에게서 어떤지는 직접 모은 궤적으로 다시 확인해야 한다.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

from nets import _import_torch

ROOT = Path(__file__).resolve().parent
MODEL_FILE = ROOT / "models" / "behavior.npz"
COLLECT_DIR = ROOT / "data" / "behavior"
GRID_PX = 400          # app.py 격자 크기 (좌표를 픽셀 단위로 반올림할 때 사용)
MAX_LEN = 256
MIN_DT = 0.015         # 이보다 촘촘한 이동 이벤트는 솎아 낸다 (마우스마다 다른 보고 주기의 영향 줄이기)
N_FEATURES = 5
SEEN_MACROS = ("순간이동", "등속 직선", "흔들림 직선", "가감속 직선")
UNSEEN_MACRO = "곡선(학습에 없음)"


# ---------------- 합성 궤적 ----------------
def _targets(rng):
    """클릭할 위치들: 격자 칸 몇 개 + 마지막에 격자 아래 [확인] 버튼."""
    n = int(rng.choice([3, 4]))
    cells = rng.choice(n * n, int(rng.integers(1, 6)), replace=False)
    pts = [((c % n + 0.5) / n, (c // n + 0.5) / n) for c in cells]
    return np.array(pts + [(0.88, 1.09)]), 1.0 / n


def _finish(rows):
    a = np.array(rows, np.float64)
    a[:, :2] = np.round(a[:, :2] * GRID_PX) / GRID_PX
    return a


def human_path(rng):
    """사람: 휘어진 경로, 앞쪽이 빠른 종 모양 속도, 지나쳤다 되돌아오기, 손떨림, 불규칙한 멈춤."""
    pts, cell = _targets(rng)
    pos, t, rows = rng.uniform(0, 1, 2), 0.0, []
    period, speed = rng.uniform(0.008, 0.017), rng.uniform(0.7, 1.5)
    tremor = rng.uniform(0.0005, 0.003)
    for p in pts:
        t += rng.lognormal(-1.2, 0.6)
        goal = p + rng.normal(0, cell * 0.13, 2)
        stops = [goal]
        if rng.random() < 0.35:
            stops.insert(0, goal + (goal - pos) * rng.uniform(0.03, 0.12) + rng.normal(0, 0.01, 2))
        for q in stops:
            d = np.linalg.norm(q - pos)
            dur = (0.12 + 0.16 * np.log2(d / 0.08 + 1)) * speed * rng.uniform(0.8, 1.25)
            k = max(int(dur / period), 2)
            u = np.linspace(0, 1, k + 1)[1:] ** rng.uniform(0.75, 1.0)
            s = 10 * u ** 3 - 15 * u ** 4 + 6 * u ** 5
            normal = np.array([-(q - pos)[1], (q - pos)[0]])
            bend = rng.normal(0, 0.09) * np.sin(np.pi * s) + rng.normal(0, 0.03) * np.sin(2 * np.pi * s)
            path = pos + (q - pos) * s[:, None] + normal * bend[:, None] + rng.normal(0, tremor, (k, 2))
            for xy in path:
                t += period * rng.uniform(0.75, 1.35)
                rows.append((*xy, t, 0))
            pos = q
        t += rng.lognormal(-2.3, 0.5)
        rows.append((*pos, t, 1))
    return _finish(rows)


def macro_path(rng, kind):
    pts, cell = _targets(rng)
    pos, t, rows = rng.uniform(0, 1, 2), 0.0, []
    wait, period, dur = rng.uniform(0.05, 0.6), rng.uniform(0.008, 0.02), rng.uniform(0.1, 0.7)
    exact = rng.random() < 0.5
    for p in pts:
        goal = p if exact else p + rng.uniform(-0.25, 0.25, 2) * cell
        t += wait * (1 if rng.random() < 0.5 else rng.uniform(0.7, 1.3))
        if kind != "순간이동":
            k = max(int(dur / period), 2)
            u = np.linspace(0, 1, k + 1)[1:]
            if kind == "가감속 직선":
                u = u * u * (3 - 2 * u)
            path = pos + (goal - pos) * u[:, None]
            if kind == "흔들림 직선":
                path = path + rng.normal(0, rng.uniform(0.001, 0.005), path.shape)
            if kind == UNSEEN_MACRO:
                normal = np.array([-(goal - pos)[1], (goal - pos)[0]])
                path = path + normal * (rng.uniform(-0.25, 0.25) * 4 * u * (1 - u))[:, None]
            for xy in path:
                t += period * (rng.uniform(0.8, 1.2) if kind == "흔들림 직선" else 1)
                rows.append((*xy, t, 0))
        t += 0.01
        rows.append((*goal, t, 1))
        pos = goal
    return _finish(rows)


# ---------------- 특징 ----------------
def to_features(events):
    """(x, y, t, click) 목록 → (길이, 5): 가로/세로 이동량, 시간 간격(log), 속력(log), 클릭 여부."""
    ev = np.asarray(events, np.float64).reshape(-1, 4)
    kept, last_t = [], -1.0
    for row in ev:
        if row[3] or row[2] - last_t >= MIN_DT:
            kept.append(row)
            last_t = row[2]
    ev = np.array(kept).reshape(-1, 4)[-MAX_LEN - 1:]
    if len(ev) < 2:
        return np.zeros((1, N_FEATURES), np.float32)
    d = np.diff(ev, axis=0)
    dt = np.clip(d[:, 2], 1e-3, 2.0)  # 오래 생각하느라 멈춘 시간은 2초로 자른다
    dist = np.hypot(d[:, 0], d[:, 1])
    return np.stack([d[:, 0] * 20, d[:, 1] * 20, np.log(dt / 0.016), np.log1p(dist / dt), ev[1:, 3]],
                    1).astype(np.float32)


class BehaviorNet:
    """GRU가 이벤트를 차례로 읽고, 모든 시점의 기억(은닉 상태) 평균으로 사람일 확률을 낸다."""

    def __init__(self, hidden=64, seed=0, device="cpu"):
        torch = _import_torch()
        torch.manual_seed(seed)
        self.torch, self.hidden, self.device, self.threshold = torch, hidden, torch.device(device), 0.5
        nn = torch.nn
        self.net = nn.ModuleDict({"gru": nn.GRU(N_FEATURES, hidden, batch_first=True),
                                  "out": nn.Sequential(nn.Linear(2 * hidden, 32), nn.ReLU(), nn.Linear(32, 1))})
        self.net.to(self.device)

    def _batch(self, seqs):
        n = max(len(s) for s in seqs)
        x = np.zeros((len(seqs), n, N_FEATURES), np.float32)
        m = np.zeros((len(seqs), n, 1), np.float32)
        for i, s in enumerate(seqs):
            x[i, :len(s)], m[i, :len(s)] = s, 1
        return self.torch.from_numpy(x).to(self.device), self.torch.from_numpy(m).to(self.device)

    def _logits(self, x, m):
        h, _ = self.net["gru"](x)
        mean = (h * m).sum(1) / m.sum(1)
        top = h.masked_fill(m == 0, -9.0).amax(1)
        return self.net["out"](self.torch.cat([mean, top], 1))[:, 0]

    def human_proba(self, seqs):
        """to_features() 결과 목록 → 사람일 확률."""
        self.net.eval()
        out = []
        with self.torch.inference_mode():
            for i in range(0, len(seqs), 512):
                out.append(self._logits(*self._batch(seqs[i:i + 512])).sigmoid().cpu().numpy())
        return np.concatenate(out)

    def judge(self, events):
        """앱에서 사용: (사람일 확률, 판정)"""
        p = float(self.human_proba([to_features(events)])[0])
        return p, "사람" if p >= self.threshold else "매크로 의심"

    def fit(self, seqs, y, epochs=8, batch=128, lr=3e-3, seed=0, log=print):
        torch = self.torch
        rng = np.random.default_rng(seed)
        opt = torch.optim.AdamW(self.net.parameters(), lr=lr)
        steps = epochs * ((len(seqs) + batch - 1) // batch)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps)
        yt = torch.from_numpy(np.asarray(y, np.float32)).to(self.device)
        for ep in range(epochs):
            self.net.train()
            t0, tot = time.time(), 0.0
            order = rng.permutation(len(seqs))
            for s in range(0, len(seqs), batch):
                idx = order[s:s + batch]
                loss = torch.nn.functional.binary_cross_entropy_with_logits(
                    self._logits(*self._batch([seqs[i] for i in idx])), yt[torch.from_numpy(idx).to(self.device)])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
                opt.step()
                sched.step()
                tot += loss.item() * len(idx)
            log(f"  [행동 GRU] epoch {ep + 1}/{epochs}  loss {tot / len(seqs):.4f}  ({time.time() - t0:.1f}s)")
        return self

    def save(self, path=MODEL_FILE):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, hidden=self.hidden, threshold=self.threshold,
                 **{"net." + k: v.cpu().numpy() for k, v in self.net.state_dict().items()})

    @classmethod
    def load(cls, path=MODEL_FILE):
        with np.load(path) as f:
            m = cls(int(f["hidden"]))
            m.threshold = float(f["threshold"])
            m.net.load_state_dict({k[4:]: m.torch.from_numpy(np.array(f[k])) for k in f.files
                                   if k.startswith("net.")})
        return m


# ---------------- 직접 모은 궤적 ----------------
def save_recording(events, label):
    COLLECT_DIR.mkdir(parents=True, exist_ok=True)
    f = COLLECT_DIR / f"{label}_{time.strftime('%Y%m%d_%H%M%S')}_{time.time_ns() % 1000000:06d}.json"
    f.write_text(json.dumps([[round(float(v), 4) for v in e] for e in events]), encoding="utf-8")


def load_recordings(label):
    return [np.array(json.loads(f.read_text(encoding="utf-8")), np.float64)
            for f in sorted(COLLECT_DIR.glob(f"{label}_*.json"))] if COLLECT_DIR.exists() else []


# ---------------- 학습 + 평가 ----------------
def make_dataset(n, seed, kinds):
    rng = np.random.default_rng(seed)
    seqs = [to_features(human_path(rng)) for _ in range(n // 2)]
    seqs += [to_features(macro_path(rng, kinds[i % len(kinds)])) for i in range(n // 2)]
    return seqs, np.r_[np.ones(n // 2), np.zeros(n // 2)]


def train(n=6000, epochs=8, seed=0, log=print, path=MODEL_FILE):
    torch = _import_torch()
    t0 = time.time()
    seqs, y = make_dataset(n, seed, SEEN_MACROS)
    real_h, real_m = load_recordings("human"), load_recordings("macro")
    # 직접 모은 궤적의 1/5 은 평가용으로 남긴다
    hold_h, hold_m = real_h[::5], real_m[::5]
    extra = [(e, 1.0) for i, e in enumerate(real_h) if i % 5] + [(e, 0.0) for i, e in enumerate(real_m) if i % 5]
    seqs += [to_features(e) for e, _ in extra]
    y = np.r_[y, [v for _, v in extra]]
    log(f"학습 궤적 {len(seqs)}개 (직접 모은 것 {len(extra)}개 포함), 준비 {time.time() - t0:.1f}초")
    t1 = time.time()
    net = BehaviorNet(seed=seed, device="cuda" if torch.cuda.is_available() else "cpu")
    net.fit(seqs, y, epochs=epochs, seed=seed, log=log)
    train_sec = time.time() - t1
    # 임계값: 검증용 사람 궤적의 1%만 매크로로 잘못 보는 지점 (정상 사용자 오차단 최소화)
    va, vy = make_dataset(2000, seed + 1000, SEEN_MACROS)
    net.threshold = float(min(np.quantile(net.human_proba(va)[vy == 1], 0.01), 0.5))
    result = {"train_seconds": train_sec, "threshold": net.threshold}
    rng = np.random.default_rng(seed + 2000)

    def human_rate(paths):
        return float((net.human_proba([to_features(p) for p in paths]) >= net.threshold).mean())

    result["사람 통과율"] = human_rate([human_path(rng) for _ in range(1000)])
    for k in SEEN_MACROS + (UNSEEN_MACRO,):
        result[f"탐지율 {k}"] = 1 - human_rate([macro_path(rng, k) for _ in range(500)])
    if hold_h:
        result[f"실제 사람 통과율 ({len(hold_h)}개)"] = human_rate(hold_h)
    if hold_m:
        result[f"실제 매크로 탐지율 ({len(hold_m)}개)"] = 1 - human_rate(hold_m)
    log(f"학습 {train_sec:.1f}초, 임계값 {net.threshold:.3f}   (아래는 학습에 쓰지 않은 궤적 기준)")
    for k, v in result.items():
        if "율" in k:
            log(f"  {k:<22} {v:.1%}")
    if path:
        net.save(path)
        log(f"저장: {path}")
    return net, result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=6000, help="합성 궤적 수")
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    train(a.n, a.epochs, a.seed)
