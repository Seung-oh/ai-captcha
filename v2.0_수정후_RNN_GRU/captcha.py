"""CAPTCHA 문제 생성기. 매번 다른 사진과 다른 문제가 나온다.

- 3x3 모드: 9장의 서로 다른 사진 중 목표 물체가 있는 사진을 모두 고르는 문제
- 4x4 모드: 한 장의 장면을 16칸으로 나누고, 목표 물체가 걸친 칸을 모두 고르는 문제
목표 물체가 하나도 없는 문제도 나오며, 그때는 '건너뛰기'가 정답이다.
"""
from dataclasses import dataclass, field

import numpy as np
from PIL import Image

SCENE = 128           # 4x4 장면의 내부 해상도 (칸 하나 = 32px)
CORE_OVERLAP = 0.25   # 물체가 칸의 25% 이상 덮으면 반드시 골라야 하는 칸
OBJ_MIN, OBJ_MAX = 44, 80


def box_tile_overlaps(box, grid=4, scene=SCENE):
    """박스 (x0,y0,x1,y1)가 각 칸을 덮는 비율 (길이 grid*grid 배열)."""
    cell = scene / grid
    x0, y0, x1, y1 = box
    out = np.zeros(grid * grid)
    for r in range(grid):
        for c in range(grid):
            w = max(0.0, min(x1, (c + 1) * cell) - max(x0, c * cell))
            h = max(0.0, min(y1, (r + 1) * cell) - max(y0, r * cell))
            out[r * grid + c] = w * h / (cell * cell)
    return out


@dataclass
class Challenge:
    mode: str                 # "3x3" | "4x4"
    grid: int
    target: int               # 목표 클래스 번호
    target_name: str          # 문제에 표시할 이름 (예: 오토바이)
    answer: set               # 반드시 골라야 하는 칸
    allowed: set              # 골라도 되는 칸 (answer 포함, 물체 가장자리가 살짝 걸친 칸)
    tiles: list = field(default=None)       # 3x3: 32x32 사진 9장
    scene: np.ndarray = None                # 4x4: 128x128 장면
    obj_box: tuple = None                   # 4x4: 붙여 넣은 물체 위치
    obj_class: int = None

    def check(self, selected):
        sel = set(selected)
        return self.answer <= sel <= self.allowed

    def tile_images(self, cell_px):
        """화면에 그릴 칸 이미지(PIL) 목록."""
        if self.mode == "3x3":
            return [Image.fromarray(t).resize((cell_px, cell_px), Image.BICUBIC) for t in self.tiles]
        big = Image.fromarray(self.scene).resize((cell_px * self.grid,) * 2, Image.BICUBIC)
        return [big.crop((c * cell_px, r * cell_px, (c + 1) * cell_px, (r + 1) * cell_px))
                for r in range(self.grid) for c in range(self.grid)]


class CaptchaGenerator:
    def __init__(self, X, y, backgrounds, class_names, seed=None):
        self.X, self.y, self.backgrounds = X, y, backgrounds
        self.names = list(class_names)
        self.K = len(self.names)
        self.by_class = [np.where(y == c)[0] for c in range(self.K)]
        self.rng = np.random.default_rng(seed)

    def new(self, mode="3x3"):
        return self._grid3() if mode == "3x3" else self._grid4()

    def _grid3(self):
        rng = self.rng
        t = int(rng.integers(self.K))
        n_t = int(rng.choice([0, 2, 3, 3, 4, 4, 5]))
        tgt = rng.choice(self.by_class[t], n_t, replace=False)
        others = rng.choice(np.where(self.y != t)[0], 9 - n_t, replace=False)
        pos = rng.permutation(9)
        tiles = [None] * 9
        for k, p in enumerate(pos):
            tiles[p] = self.X[tgt[k]] if k < n_t else self.X[others[k - n_t]]
        ans = {int(p) for p in pos[:n_t]}
        return Challenge("3x3", 3, t, self.names[t], ans, set(ans), tiles=tiles)

    def _grid4(self):
        rng = self.rng
        t = int(rng.integers(self.K))
        present = rng.random() < 0.8
        obj_cls = t if present else int(rng.choice([c for c in range(self.K) if c != t]))
        obj = self.X[rng.choice(self.by_class[obj_cls])]

        bg = Image.fromarray(self.backgrounds[rng.integers(len(self.backgrounds))])
        if rng.random() < 0.5:
            bg = bg.transpose(Image.FLIP_LEFT_RIGHT)
        scene = bg.resize((SCENE, SCENE), Image.BICUBIC)
        s = int(rng.integers(OBJ_MIN, OBJ_MAX + 1))
        x0, y0 = (int(v) for v in rng.integers(0, SCENE - s + 1, 2))
        scene.paste(Image.fromarray(obj).resize((s, s), Image.BICUBIC), (x0, y0))
        box = (x0, y0, x0 + s, y0 + s)

        if present:
            ov = box_tile_overlaps(box)
            ans = {int(i) for i in np.where(ov >= CORE_OVERLAP)[0]}
            allowed = {int(i) for i in np.where(ov > 0)[0]}
        else:
            ans, allowed = set(), set()
        return Challenge("4x4", 4, t, self.names[t], ans, allowed,
                         scene=np.asarray(scene), obj_box=box, obj_class=obj_cls)
