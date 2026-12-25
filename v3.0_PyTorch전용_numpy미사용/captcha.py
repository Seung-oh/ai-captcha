"""CAPTCHA 문제 생성기. 매번 다른 사진과 다른 문제가 나온다.

- 3x3 모드: 9장의 서로 다른 사진 중 목표 물체가 있는 사진을 모두 고르는 문제
- 4x4 모드: 한 장의 장면을 16칸으로 나누고, 목표 물체가 걸친 칸을 모두 고르는 문제
목표 물체가 하나도 없는 문제도 나오며, 그때는 '건너뛰기'가 정답이다.
"""
import random
from dataclasses import dataclass

import torch
from PIL import Image

from imaging import to_image, to_tensor

SCENE = 128           # 4x4 장면의 내부 해상도 (칸 하나 = 32px)
CORE_OVERLAP = 0.25   # 물체가 칸의 25% 이상 덮으면 반드시 골라야 하는 칸
OBJ_MIN, OBJ_MAX = 44, 80


def box_tile_overlaps(boxes, grid=4, scene=SCENE):
    """박스들 (M, 4) = (x0,y0,x1,y1)이 각 칸을 덮는 비율 → (M, grid*grid)."""
    cell = scene / grid
    start = torch.arange(grid, device=boxes.device) * cell
    x0, y0, x1, y1 = (v[:, None] for v in boxes.unbind(1))
    w = (torch.minimum(x1, start + cell) - torch.maximum(x0, start)).clamp(min=0)
    h = (torch.minimum(y1, start + cell) - torch.maximum(y0, start)).clamp(min=0)
    return (h[:, :, None] * w[:, None, :]).flatten(1) / (cell * cell)


@dataclass
class Challenge:
    mode: str                    # "3x3" | "4x4"
    grid: int
    target: int                  # 목표 클래스 번호
    target_name: str             # 문제에 표시할 이름 (예: 오토바이)
    answer: set                  # 반드시 골라야 하는 칸
    allowed: set                 # 골라도 되는 칸 (answer 포함, 물체 가장자리가 살짝 걸친 칸)
    tiles: torch.Tensor = None   # 3x3: (9, 32, 32, 3)
    scene: torch.Tensor = None   # 4x4: (128, 128, 3)
    obj_box: tuple = None        # 4x4: 붙여 넣은 물체 위치
    obj_class: int = None

    def check(self, selected):
        return self.answer <= set(selected) <= self.allowed

    def tile_images(self, cell_px):
        """화면에 그릴 칸 이미지(PIL) 목록."""
        if self.mode == "3x3":
            return [to_image(t).resize((cell_px, cell_px), Image.BICUBIC) for t in self.tiles]
        big = to_image(self.scene).resize((cell_px * self.grid,) * 2, Image.BICUBIC)
        return [big.crop((c * cell_px, r * cell_px, (c + 1) * cell_px, (r + 1) * cell_px))
                for r in range(self.grid) for c in range(self.grid)]


class CaptchaGenerator:
    def __init__(self, X, y, backgrounds, class_names, seed=None):
        self.X, self.backgrounds = X, backgrounds
        self.names = list(class_names)
        self.K = len(self.names)
        self.y = y.tolist()
        self.by_class = [[i for i, v in enumerate(self.y) if v == c] for c in range(self.K)]
        self.rng = random.Random(seed)

    def new(self, mode="3x3"):
        return self._grid3() if mode == "3x3" else self._grid4()

    def _grid3(self):
        rng = self.rng
        t = rng.randrange(self.K)
        n_t = rng.choice([0, 2, 3, 3, 4, 4, 5])
        targets = rng.sample(self.by_class[t], n_t)
        others = rng.sample([i for i, v in enumerate(self.y) if v != t], 9 - n_t)
        photos = [(i, True) for i in targets] + [(i, False) for i in others]
        rng.shuffle(photos)
        ans = {pos for pos, (_, is_target) in enumerate(photos) if is_target}
        return Challenge("3x3", 3, t, self.names[t], ans, set(ans), tiles=self.X[[i for i, _ in photos]])

    def _grid4(self):
        rng = self.rng
        t = rng.randrange(self.K)
        present = rng.random() < 0.8
        obj_cls = t if present else rng.choice([c for c in range(self.K) if c != t])
        obj = to_image(self.X[rng.choice(self.by_class[obj_cls])])

        bg = to_image(self.backgrounds[rng.randrange(len(self.backgrounds))])
        if rng.random() < 0.5:
            bg = bg.transpose(Image.FLIP_LEFT_RIGHT)
        scene = bg.resize((SCENE, SCENE), Image.BICUBIC)
        s = rng.randint(OBJ_MIN, OBJ_MAX)
        x0, y0 = rng.randint(0, SCENE - s), rng.randint(0, SCENE - s)
        scene.paste(obj.resize((s, s), Image.BICUBIC), (x0, y0))
        box = (x0, y0, x0 + s, y0 + s)

        ans, allowed = set(), set()
        if present:
            ov = box_tile_overlaps(torch.tensor([box], dtype=torch.float64))[0].tolist()
            ans = {i for i, v in enumerate(ov) if v >= CORE_OVERLAP}
            allowed = {i for i, v in enumerate(ov) if v > 0}
        return Challenge("4x4", 4, t, self.names[t], ans, allowed,
                         scene=to_tensor(scene), obj_box=box, obj_class=obj_cls)
