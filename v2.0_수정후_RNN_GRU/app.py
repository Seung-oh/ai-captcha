"""'로봇이 아닙니다' CAPTCHA 화면 + AI 자동 풀이.

    py app.py                                  # models/ 에 적용된 모델 사용
    py app.py --model 2                        # '누적 학습 2회' 모델 중 가장 최근 것 (0 = 기존 모델)
    py app.py --model 2026-12-10_13-10-44      # runs/ 의 기록 이름으로 지정해도 된다

- 화면 아래 [모델 선택…] 으로 모델을 바꿀 수 있다. 창을 열 때마다 runs/ 를 다시 읽으므로
  새로 학습한 모델은 앱을 다시 켜지 않아도 바로 목록에 나온다 (기존 모델 맨 위, 최신순/CNN 정확도순 정렬).
- 아래 통계의 'AI 3/5'는 이 모델로 문제를 푼 시도 횟수 중 통과 횟수다.
- 타일을 클릭해 직접 풀 수 있다 (선택하면 '건너뛰기' 버튼이 '확인'으로 바뀜).
- [AI 풀기]를 누르면 학습된 AI(CNN/RNN+SVM+K-means)가 타일을 체크하고 제출한다.
- ↻ 새 문제,  3×3 / 4×4 모드 전환,  AI 점수 표시,  AI 자동 반복.
- 제출하면 행동 분석 GRU(behavior.py)가 마우스 움직임을 보고 사람/매크로를 판정해 표시한다 (채점에는 영향 없음).
- py app.py --collect human : 푸는 동안의 마우스 궤적을 이 컴퓨터의 data/behavior/ 에 저장한다 (기본은 저장 안 함).
"""
import argparse
import json
import time
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

from PIL import Image, ImageTk

import behavior
from captcha import SCENE, CaptchaGenerator
from data import load_dataset
from model_picker import pick_model
from nets import NUMPY_ARCH, torch_available
from runs_info import count_label, lineage, load_runs, model_entries
from solver import MODEL_DIR, CaptchaSolver

BLUE = "#3b7ded"
GRID_PX = 400
GAP = 4
FONT = "맑은 고딕"
RUNS_DIR = Path(__file__).resolve().parent / "runs"


def josa_iga(word):
    """받침이 있으면 '이', 없으면 '가' (예: 오토바이가, 산이)."""
    code = ord(word[-1]) - 0xAC00
    return "이" if 0 <= code < 11172 and code % 28 else "가"


class CaptchaApp:
    def __init__(self, root, model_dir=None, collect=None):
        self.root = root
        root.title("로봇이 아닙니다 - AI CAPTCHA")
        root.configure(bg="#2b2b2b")
        root.resizable(False, False)

        meta = {}
        if (MODEL_DIR / "meta.json").exists():
            meta = json.loads((MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
        ds = load_dataset(meta.get("data", "cifar100"), meta.get("custom_dir"))
        self.gen = CaptchaGenerator(ds["X_pool"], ds["y_pool"], ds["backgrounds"],
                                    [str(n) for n in ds["class_ko"]])
        self.model_dir = Path(model_dir) if model_dir else MODEL_DIR
        self.solver, self.load_error = None, None
        if CaptchaSolver.available(self.model_dir):
            try:
                self.solver = CaptchaSolver.load(self.model_dir)
            except RuntimeError as e:  # PyTorch 모델인데 PyTorch가 없는 경우
                self.load_error = str(e)
                # 앱이 멈추지 않도록 가장 최근의 넘파이 모델로 대신 푼다
                spare = [m["dir"] for m in model_entries() if m["arch"] == NUMPY_ARCH]
                if spare:
                    self.model_dir = spare[-1]
                    self.solver = CaptchaSolver.load(self.model_dir)
        self.collect = collect
        self.behavior = behavior.BehaviorNet.load() if torch_available() and behavior.MODEL_FILE.exists() else None
        self.model_count = lineage(self.model_dir)[0]

        self.mode = "3x3"
        self.stats = {"사람": [0, 0], "AI": [0, 0]}
        self.show_scores = tk.BooleanVar(value=False)
        self.auto = tk.BooleanVar(value=False)
        self._photos = []
        self._build_ui()
        self.new_challenge()
        if self.load_error:
            self.status.config(text=self.load_error + ("\n(설치 전까지 CNN (numpy) 모델로 대신 풉니다)" if self.solver else ""),
                               fg="#ffb74d")
        elif self.solver is None:
            self.status.config(text="학습된 모델이 없습니다. 'py train.py'를 먼저 실행하세요.\n(직접 풀기는 가능합니다)",
                               fg="#ffb74d")

    # ---------------- UI ----------------
    def _build_ui(self):
        card = tk.Frame(self.root, bg="white", padx=8, pady=8)
        card.pack(padx=14, pady=(14, 6))

        header = tk.Frame(card, bg=BLUE, padx=18, pady=14)
        header.pack(fill="x")
        self.lbl_pre = tk.Label(header, text="", bg=BLUE, fg="white", font=(FONT, 10), anchor="w")
        self.lbl_target = tk.Label(header, text="", bg=BLUE, fg="white", font=(FONT, 22, "bold"), anchor="w")
        self.lbl_sub = tk.Label(header, text="", bg=BLUE, fg="white", font=(FONT, 10), anchor="w", justify="left")
        self.lbl_target.pack(fill="x")
        self.lbl_sub.pack(fill="x")

        self.canvas = tk.Canvas(card, width=GRID_PX, height=GRID_PX, bg="white", highlightthickness=0)
        self.canvas.pack(pady=(8, 8))
        self.canvas.bind("<Button-1>", self.on_click)
        self.root.bind("<Motion>", self.on_motion)

        tk.Frame(card, bg="#dddddd", height=1).pack(fill="x")
        bar = tk.Frame(card, bg="white", pady=8)
        bar.pack(fill="x")
        icon = dict(bg="white", fg="#555555", bd=0, activebackground="#eeeeee", cursor="hand2")
        tk.Button(bar, text="↻", font=("Segoe UI Symbol", 18), command=self.new_challenge, **icon).pack(side="left", padx=(4, 6))
        self.btn_mode = tk.Button(bar, text="4×4 모드", font=(FONT, 9), command=self.toggle_mode, **icon)
        self.btn_mode.pack(side="left", padx=6)
        self.btn_ai = tk.Button(bar, text="🤖 AI 풀기", font=(FONT, 10, "bold"), command=self.ai_solve,
                                bg="#eef3fd", fg=BLUE, bd=0, padx=10, pady=4, cursor="hand2")
        self.btn_ai.pack(side="left", padx=6)
        self.btn_verify = tk.Button(bar, text="건너뛰기", font=(FONT, 11, "bold"), bg=BLUE, fg="white",
                                    activebackground="#2f66cc", activeforeground="white", bd=0,
                                    width=9, pady=6, cursor="hand2", command=lambda: self.verify("사람"))
        self.btn_verify.pack(side="right", padx=4)

        panel = tk.Frame(self.root, bg="#2b2b2b")
        panel.pack(fill="x", padx=14, pady=(0, 12))
        self.status = tk.Label(panel, text="", bg="#2b2b2b", fg="white", font=(FONT, 11, "bold"),
                               justify="left", anchor="w", wraplength=GRID_PX + 16)
        self.status.pack(fill="x")
        self.lbl_behavior = tk.Label(panel, text="", bg="#2b2b2b", fg="#ce93d8", font=(FONT, 9), anchor="w")
        self.lbl_behavior.pack(fill="x")
        self.lbl_stats = tk.Label(panel, text="", bg="#2b2b2b", fg="#bbbbbb", font=(FONT, 9), anchor="w")
        self.lbl_stats.pack(fill="x", pady=(2, 4))
        mrow = tk.Frame(panel, bg="#2b2b2b")
        mrow.pack(fill="x", pady=(0, 4))
        tk.Label(mrow, text="AI 모델", bg="#2b2b2b", fg="#dddddd", font=(FONT, 9)).pack(side="left")
        self.lbl_model = tk.Label(mrow, text=self._model_text(), bg="#2b2b2b", fg="#90caf9",
                                  font=(FONT, 9, "bold"), anchor="w")
        self.lbl_model.pack(side="left", fill="x", expand=True, padx=(6, 0))
        tk.Button(mrow, text="모델 선택…", font=(FONT, 9), bg="#444444", fg="white", bd=0, padx=8,
                  activebackground="#555555", activeforeground="white", cursor="hand2",
                  command=self.open_picker).pack(side="right")
        opts = dict(bg="#2b2b2b", fg="#dddddd", selectcolor="#444444", activebackground="#2b2b2b",
                    activeforeground="white", font=(FONT, 9))
        tk.Checkbutton(panel, text="AI 점수 표시", variable=self.show_scores, command=self.on_toggle_scores, **opts).pack(side="left")
        tk.Checkbutton(panel, text="AI 자동 반복", variable=self.auto, command=self.on_toggle_auto, **opts).pack(side="left", padx=10)
        self._update_stats()

    # ---------------- 문제 ----------------
    def new_challenge(self):
        if getattr(self, "_pending", None):
            self.root.after_cancel(self._pending)
            self._pending = None
        self.ch = self.gen.new(self.mode)
        self.events = []  # 마우스 이벤트 (x, y, t, click) — 행동 분석 GRU 입력
        self.selected = set()
        self.solution = None
        self.feedback = False
        self.locked = False
        name = self.ch.target_name
        noun = "이미지" if self.mode == "3x3" else "타일"
        self.lbl_target.config(text=name)
        self.lbl_sub.config(text=f"{josa_iga(name)} 있는 {noun}을 모두 선택하세요\n아무것도 없으면 건너뛰기를 클릭하세요.")
        if self.show_scores.get() and self.solver:
            self.solution = self.solver.solve(self.ch)
        if not self.auto.get():
            self.status.config(text="", fg="white")
        self._update_stats()
        self.render()
        if self.auto.get() and self.solver:
            self._pending = self.root.after(500, self.ai_solve)

    def toggle_mode(self):
        self.mode = "4x4" if self.mode == "3x3" else "3x3"
        self.btn_mode.config(text="3×3 모드" if self.mode == "4x4" else "4×4 모드")
        self.new_challenge()

    # ---------------- 그리기 ----------------
    def render(self):
        c = self.canvas
        c.delete("all")
        self._photos = []
        n = self.ch.grid
        cell = GRID_PX // n
        imgs = self.ch.tile_images(cell)
        sc = self.solution.tile_scores if (self.show_scores.get() and self.solution) else None

        for i, img in enumerate(imgs):
            r, col = divmod(i, n)
            x0, y0 = col * cell, r * cell
            if i in self.selected:
                small = int(cell * 0.8)
                ph = ImageTk.PhotoImage(img.resize((small, small), Image.BICUBIC))
                c.create_image(x0 + (cell - small) // 2, y0 + (cell - small) // 2, image=ph, anchor="nw")
            else:
                ph = ImageTk.PhotoImage(img)
                c.create_image(x0, y0, image=ph, anchor="nw")
            self._photos.append(ph)

        if sc is not None:
            for i, s in enumerate(sc):
                r, col = divmod(i, n)
                x1, y1 = (col + 1) * cell - 6, (r + 1) * cell - 6
                c.create_rectangle(x1 - 40, y1 - 18, x1, y1, fill="#000000", stipple="gray50", outline="")
                c.create_text(x1 - 20, y1 - 9, text=f"{s:.2f}", fill="#ffeb3b", font=(FONT, 9, "bold"))
            if self.ch.mode == "4x4" and self.solution.box:
                k = GRID_PX / SCENE
                bx = [v * k for v in self.solution.box]
                c.create_rectangle(*bx, outline="#ff5252", width=2, dash=(5, 3))

        for k in range(1, n):  # 칸 사이 흰 선
            c.create_line(k * cell, 0, k * cell, GRID_PX, fill="white", width=GAP)
            c.create_line(0, k * cell, GRID_PX, k * cell, fill="white", width=GAP)

        for i in self.selected:  # 선택 표시 (파란 체크)
            r, col = divmod(i, n)
            x0, y0 = col * cell + 4, r * cell + 4
            c.create_oval(x0, y0, x0 + 24, y0 + 24, fill=BLUE, outline="white", width=2)
            c.create_text(x0 + 12, y0 + 12, text="✓", fill="white", font=(FONT, 11, "bold"))

        if self.feedback:  # 채점 결과: 초록 = 정답 칸, 빨강 = 잘못 고른 칸
            for i in range(n * n):
                r, col = divmod(i, n)
                box = (col * cell + 3, r * cell + 3, (col + 1) * cell - 3, (r + 1) * cell - 3)
                if i in self.ch.answer:
                    c.create_rectangle(*box, outline="#2ecc71", width=4)
                elif i in self.selected and i not in self.ch.allowed:
                    c.create_rectangle(*box, outline="#ff3b30", width=4)

        self.btn_verify.config(text="확인" if self.selected else "건너뛰기")

    # ---------------- 행동 분석 ----------------
    def _record(self, x, y, click):
        self.events.append((x, y, time.perf_counter(), click))

    def _pointer(self):
        """마우스 위치를 격자 크기 = 1 인 좌표로."""
        return ((self.root.winfo_pointerx() - self.canvas.winfo_rootx()) / GRID_PX,
                (self.root.winfo_pointery() - self.canvas.winfo_rooty()) / GRID_PX)

    def on_motion(self, _ev):
        if not self.locked:
            self._record(*self._pointer(), 0)

    def judge_behavior(self, who):
        if who == "사람" and self.collect:
            behavior.save_recording(self.events, self.collect)
        if self.behavior is None:
            self.lbl_behavior.config(text="행동 분석: 꺼짐 (py behavior.py 로 학습하면 켜짐)" if torch_available()
                                     else "행동 분석: 꺼짐 (PyTorch 필요)")
            return
        p, verdict = self.behavior.judge(self.events)
        self.lbl_behavior.config(text=f"행동 분석 GRU: {verdict} (사람일 확률 {p:.0%}, 이벤트 {len(self.events)}개)")

    # ---------------- 동작 ----------------
    def on_click(self, ev):
        if self.locked:
            return
        cell = GRID_PX // self.ch.grid
        col, r = min(ev.x // cell, self.ch.grid - 1), min(ev.y // cell, self.ch.grid - 1)
        self._record(ev.x / GRID_PX, ev.y / GRID_PX, 1)
        self.selected ^= {r * self.ch.grid + col}
        self.render()

    def verify(self, who):
        if self.locked and who == "사람":
            return
        self.locked = True
        if who == "사람":
            self._record(*self._pointer(), 1)
        else:
            self._record(0.88, 1.09, 1)  # AI는 마우스를 움직이지 않고 바로 제출한다
        self.judge_behavior(who)
        ok = self.ch.check(self.selected)
        self.stats[who][0] += ok
        self.stats[who][1] += 1
        self.feedback = True
        if ok:
            msg = f"✔ {who}: 통과했습니다 — 로봇이 아닙니다"
            if not self.ch.answer:
                msg += " (목표 물체 없음 → 건너뛰기)"
            self.status.config(text=msg, fg="#69f0ae")
        else:
            hint = "정답은 '건너뛰기'였습니다" if not self.ch.answer else "초록 테두리가 정답 칸입니다"
            self.status.config(text=f"✘ {who}: 실패 — 다시 시도하세요 ({hint})", fg="#ff8a80")
        self._update_stats()
        self.render()
        self._pending = self.root.after(1400 if self.auto.get() else 2000, self.new_challenge)

    def ai_solve(self):
        self._pending = None
        if self.solver is None:
            messagebox.showinfo("AI", self.load_error or "학습된 모델이 없습니다.\n터미널에서 'py train.py'를 먼저 실행하세요.")
            return
        if self.locked:
            return
        self.locked = True
        self.selected = set()
        self.events = []
        self.solution = self.solver.solve(self.ch)
        self.status.config(text="🤖 AI가 사진을 분석하고 있습니다...", fg="#90caf9")
        order = list(self.solution.selected)

        def step(k):
            if k < len(order):
                self.selected.add(order[k])
                n = self.ch.grid
                self._record((order[k] % n + 0.5) / n, (order[k] // n + 0.5) / n, 1)
                self.render()
                self._pending = self.root.after(200, step, k + 1)
            else:
                self.render()
                self._pending = self.root.after(450, self.verify, "AI")

        self._pending = self.root.after(250, step, 0)

    def _model_text(self):
        c, t, _ = lineage(self.model_dir)
        star = " ★앱 적용 모델" if self.model_dir.resolve() == MODEL_DIR.resolve() else ""
        return f"{count_label(c, t)}{star}"

    def open_picker(self):
        if self.locked and self.auto.get():
            self.auto.set(False)
        e = pick_model(self.root, self.model_dir)
        if e:
            self.on_model_change(e["dir"], e["label"])

    def on_model_change(self, d, label):
        d = Path(d)
        if d.resolve() == self.model_dir.resolve() and self.solver:
            return
        try:
            solver = CaptchaSolver.load(d)
        except RuntimeError as err:
            messagebox.showwarning("모델을 열 수 없음", str(err))
            return
        self.model_dir, self.solver, self.load_error = d, solver, None
        self.model_count = lineage(d)[0]
        self.lbl_model.config(text=self._model_text())
        self.stats["AI"] = [0, 0]  # 모델이 바뀌었으니 AI 통과율은 새로 센다
        self.status.config(text=f"AI 모델 변경: {label}", fg="#90caf9")
        self.solution = self.solver.solve(self.ch) if self.show_scores.get() else None
        self._update_stats()
        self.render()

    def on_toggle_scores(self):
        if self.show_scores.get() and self.solver and self.solution is None:
            self.solution = self.solver.solve(self.ch)
        self.render()

    def on_toggle_auto(self):
        if self.auto.get() and not self.locked:
            self.ai_solve()

    def _update_stats(self):
        def fmt(who):
            ok, n = self.stats[who]
            return f"{who} {ok}/{n}" + (f" ({ok / n:.0%})" if n else "")
        self.lbl_stats.config(text=f"모드 {self.mode}   |   {fmt('사람')}   |   "
                                   f"{fmt('AI')}  ← 누적 학습 {self.model_count}회 모델")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None,
                    help="누적 학습 횟수(예: 2, 0 = 기존 모델), runs/ 안의 기록 이름, 또는 모델 폴더 경로")
    ap.add_argument("--collect", choices=("human", "macro"), default=None,
                    help="직접 푼 마우스 궤적을 이 라벨로 data/behavior/ 에 저장 (behavior.py 학습용)")
    args = ap.parse_args()
    model_dir = None
    if args.model:
        p = Path(args.model)
        cand = [p, p / "model", RUNS_DIR / args.model / "model"]
        if args.model.isdigit():  # --model 2  →  '누적 학습 2회' 모델 (같은 횟수가 여럿이면 최근 것)
            cand = [h["_dir"] / "model" for h in reversed(load_runs()) if h["count"] == int(args.model)] + cand
        model_dir = next((c for c in cand if CaptchaSolver.available(c)), None)
        if model_dir is None:
            raise SystemExit(f"모델을 찾을 수 없습니다: {args.model}")
    root = tk.Tk()
    CaptchaApp(root, model_dir, args.collect)
    root.mainloop()


if __name__ == "__main__":
    main()
