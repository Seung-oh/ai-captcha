"""CAPTCHA를 푸는 AI: 신경망(CNN / CNN+RNN) + SVM + K-means. 모든 계산을 torch 텐서로 한다.

1) 신경망 : 타일(또는 장면 조각) 사진에서 특징 256개를 뽑고, 클래스별 확률도 낸다.
2) SVM    : 특징으로 '목표 물체인가?'를 w·x+b 로 판정한다.
3) 점수   : 0.5 * 신경망 확률 + 0.5 * sigmoid(2 * SVM 값)
4) K-means(k=2): 점수를 높은 그룹 / 낮은 그룹으로 나눠 높은 그룹을 선택한다.
   - 4x4 장면: 슬라이딩 윈도우 점수를 K-means로 나눠 '물체 창'을 찾고, 그 위치로 칸을 고른다.

analyze_many()는 여러 문제를 한 번에 GPU로 계산한다 (임계값 조정과 평가가 빨라진다).
"""
import json
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from archs import MODEL_FILES
from captcha import SCENE, box_tile_overlaps
from kmeans import split_high
from nets import TorchNet
from runs_info import MODEL_DIR
from svm import LinearSVM

WINDOW_SIZES = (40, 56, 72)
STRIDE = 8
SELECT_OVERLAP = 0.1  # 추정한 물체 박스가 칸을 이 비율 이상 덮으면 선택 (v2.0에서 검증용 문제로 고른 값)
SCENES_PER_BATCH = 16

_WINDOWS = torch.tensor([(x, y, x + s, y + s) for s in WINDOW_SIZES
                         for y in range(0, SCENE - s + 1, STRIDE) for x in range(0, SCENE - s + 1, STRIDE)],
                        dtype=torch.float32)


def _iou_matrix(b):
    wh = (torch.minimum(b[:, None, 2:], b[None, :, 2:]) - torch.maximum(b[:, None, :2], b[None, :, :2])).clamp(min=0)
    inter, area = wh.prod(-1), (b[:, 2:] - b[:, :2]).prod(-1)
    return inter / (area[:, None] + area[None] - inter)


@dataclass
class Solution:
    selected: list      # AI가 고른 칸 번호
    tile_scores: list   # 칸별 점수 (화면 표시용)
    box: tuple = None   # 4x4: AI가 추정한 물체 위치


class CaptchaSolver:
    def __init__(self, net, svm, class_names, thr3=0.5, thr4=0.5):
        self.net, self.svm, self.class_names = net, svm, list(class_names)
        self.thr3, self.thr4 = thr3, thr4
        self.windows = _WINDOWS.to(net.device)
        self.win_iou = _iou_matrix(self.windows)
        self.win_cover = box_tile_overlaps(self.windows) >= 0.5

    @staticmethod
    def available(model_dir=MODEL_DIR):
        return all((model_dir / f).exists() for f in MODEL_FILES)

    @classmethod
    def load(cls, model_dir=MODEL_DIR):
        meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
        net = TorchNet.load(model_dir / "net.pt")
        return cls(net, LinearSVM.load(model_dir / "svm.pt", net.device),
                   meta["class_names"], meta["threshold_3x3"], meta["threshold_4x4"])

    def target_scores(self, imgs, targets):
        """사진마다 '그 사진의 목표 물체일 점수'. targets: 사진별 목표 클래스 번호."""
        feats, probs = self.net.features_and_proba(imgs)
        col = targets.to(self.net.device)[:, None]
        svm_val = self.svm.decision_function(feats).gather(1, col)[:, 0]
        return 0.5 * probs.gather(1, col)[:, 0] + 0.5 * torch.sigmoid(2.0 * svm_val).float()

    def _crops(self, scenes):
        """장면 (N,128,128,3) → 창 조각 (N*창 수, 3, 32, 32). _WINDOWS 와 같은 순서."""
        x = self.net.to_float(scenes)
        out = []
        for s in WINDOW_SIZES:
            u = x.unfold(2, s, STRIDE).unfold(3, s, STRIDE)                 # (N, 3, 세로 개수, 가로 개수, s, s)
            N, C, ny, nx = u.shape[:4]
            u = u.permute(0, 2, 3, 1, 4, 5).reshape(-1, C, s, s)
            out.append(F.interpolate(u, size=(32, 32), mode="bilinear", antialias=True).reshape(N, ny * nx, C, 32, 32))
        return torch.cat(out, 1).flatten(0, 1)

    # analyze: 모델 계산 (무거움),  decide: 임계값으로 결정 (가벼움) — 임계값 튜닝 때 재사용
    @torch.inference_mode()
    def analyze_many(self, chs):
        """같은 모드의 문제 목록 → 문제별 분석 결과."""
        if chs[0].mode == "3x3":
            targets = torch.tensor([c.target for c in chs]).repeat_interleave(9)
            s = self.target_scores(torch.cat([c.tiles for c in chs]), targets).reshape(-1, 9)
            flat = s.amax(1, keepdim=True) - s.amin(1, keepdim=True) < 0.1  # 모두 비슷하면 나눌 필요가 없다
            high = split_high(s) | flat
            return [{"scores": a, "high": b} for a, b in zip(s.tolist(), high.tolist())]
        out = []
        for i in range(0, len(chs), SCENES_PER_BATCH):
            part = chs[i:i + SCENES_PER_BATCH]
            targets = torch.tensor([c.target for c in part]).repeat_interleave(len(self.windows))
            ws = self.target_scores(self._crops(torch.stack([c.scene for c in part])), targets)
            ws = ws.reshape(len(part), -1)
            best, at = ws.max(1)
            # K-means(k=2)로 창 점수를 나눠 '물체가 있는 창' 그룹을 고르고, 최고점 창과 겹치는 것만 남긴다
            weight = ws * (split_high(ws) & (self.win_iou[at] >= 0.3))
            box = weight @ self.windows / weight.sum(1, keepdim=True)
            heat = (ws[:, :, None] * self.win_cover).amax(1)  # 칸별 표시용 점수: 칸을 절반 이상 덮는 창 중 최고 점수
            for b, bx, ov, h in zip(best.tolist(), box.tolist(), box_tile_overlaps(box).tolist(), heat.tolist()):
                out.append({"best": b, "box": tuple(bx), "overlap": ov, "heat": h})
        return out

    def decide(self, ch, an, thr=None):
        if ch.mode == "3x3":
            thr = self.thr3 if thr is None else thr
            return Solution([i for i, (s, h) in enumerate(zip(an["scores"], an["high"])) if h and s >= thr],
                            an["scores"])
        thr = self.thr4 if thr is None else thr
        if an["best"] < thr:
            return Solution([], an["heat"])
        return Solution([i for i, v in enumerate(an["overlap"]) if v >= SELECT_OVERLAP], an["heat"], an["box"])

    def solve(self, ch, thr=None):
        return self.decide(ch, self.analyze_many([ch])[0], thr)
