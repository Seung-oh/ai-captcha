"""CAPTCHA를 푸는 AI: CNN(또는 CNN+RNN) + SVM + K-means.

1) CNN  : 타일(또는 장면 조각) 사진에서 특징 256개를 뽑고, 클래스별 확률도 낸다.
2) SVM  : CNN 특징으로 '목표 물체인가?'를 w·x+b 로 판정한다.
3) 점수 : 0.5 * CNN 확률 + 0.5 * sigmoid(2 * SVM 값)
4) K-means(k=2): 점수를 높은 그룹 / 낮은 그룹으로 나눠 높은 그룹을 선택한다.
   - 4x4 장면: 슬라이딩 윈도우 점수를 K-means로 나눠 '물체 창'을 찾고, 그 위치로 칸을 고른다.
"""
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from captcha import SCENE, box_tile_overlaps
from kmeans import KMeans, split_high_low
from nets import load_net
from svm import LinearSVM

MODEL_DIR = Path(__file__).resolve().parent / "models"
WINDOW_SIZES = (40, 56, 72)
STRIDE = 8
SELECT_OVERLAP = 0.1  # 추정한 물체 박스가 칸을 이 비율 이상 덮으면 선택 (검증용 문제로 고른 값, v1.0은 0.2)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def _iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


_WINDOWS = [(x, y, x + s, y + s) for s in WINDOW_SIZES
            for y in range(0, SCENE - s + 1, STRIDE) for x in range(0, SCENE - s + 1, STRIDE)]


@dataclass
class Solution:
    selected: list            # AI가 고른 칸 번호
    tile_scores: np.ndarray   # 칸별 점수 (화면 표시용)
    box: tuple = None         # 4x4: AI가 추정한 물체 위치


class CaptchaSolver:
    def __init__(self, cnn, svm, class_names, thr3=0.5, thr4=0.5):
        self.cnn, self.svm, self.class_names = cnn, svm, list(class_names)
        self.thr3, self.thr4 = thr3, thr4

    @staticmethod
    def available(model_dir=MODEL_DIR):
        return all((Path(model_dir) / f).exists() for f in ("cnn.npz", "svm.npz", "meta.json"))

    @classmethod
    def load(cls, model_dir=MODEL_DIR):
        model_dir = Path(model_dir)
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        return cls(load_net(model_dir / "cnn.npz"), LinearSVM.load(model_dir / "svm.npz"),
                   meta["class_names"], meta["threshold_3x3"], meta["threshold_4x4"])

    def target_scores(self, imgs, target):
        feats, probs = self.cnn.features_and_proba(imgs)
        svm_val = self.svm.decision_function(feats)[:, target]
        return 0.5 * probs[:, target] + 0.5 * sigmoid(2.0 * svm_val)

    # analyze: 모델 계산 (무거움),  decide: 임계값으로 결정 (가벼움) — 임계값 튜닝 때 재사용
    def analyze(self, ch):
        if ch.mode == "3x3":
            return {"scores": self.target_scores(np.stack(ch.tiles), ch.target)}
        scene = Image.fromarray(ch.scene)
        crops = np.stack([np.asarray(scene.crop(w).resize((32, 32), Image.BILINEAR)) for w in _WINDOWS])
        ws = self.target_scores(crops, ch.target)
        heat = np.zeros(ch.grid * ch.grid)  # 칸별 표시용 점수: 칸을 절반 이상 덮는 창 중 최고 점수
        for w, s in zip(_WINDOWS, ws):
            cover = box_tile_overlaps(w, ch.grid)
            heat = np.where(cover >= 0.5, np.maximum(heat, s), heat)
        return {"win_scores": ws, "heat": heat}

    def decide(self, ch, an, thr=None):
        if ch.mode == "3x3":
            thr = self.thr3 if thr is None else thr
            return Solution(split_high_low(an["scores"], thr), an["scores"])

        thr = self.thr4 if thr is None else thr
        ws = an["win_scores"]
        best = int(ws.argmax())
        if ws[best] < thr:
            return Solution([], an["heat"])
        # K-means(k=2)로 창 점수를 나눠 '물체가 있는 창' 그룹을 고른다
        km = KMeans(2, init=[[ws.min()], [ws.max()]]).fit(ws[:, None])
        high = km.labels == int(km.centers[:, 0].argmax())
        cand = [i for i in np.where(high)[0] if _iou(_WINDOWS[i], _WINDOWS[best]) >= 0.3]
        wts = ws[cand]
        box = tuple(float(v) for v in (np.array([_WINDOWS[i] for i in cand]) * wts[:, None]).sum(0) / wts.sum())
        ov = box_tile_overlaps(box, ch.grid)
        return Solution([int(i) for i in np.where(ov >= SELECT_OVERLAP)[0]], an["heat"], box)

    def solve(self, ch, thr=None):
        return self.decide(ch, self.analyze(ch), thr)
