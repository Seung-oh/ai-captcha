"""저장된 학습 기록 보기.

    py history_viewer.py

runs/ 폴더에 저장된 학습 기록(train_gui.py로 학습할 때마다 자동 저장)을 골라서
- 손실/정확도 그래프, 임계값별 통과율 그래프
- [▶ 재생] 으로 학습 과정을 epoch 순서대로 다시 보기
- 결과 요약, 학습 로그 전체
- 여러 번 학습한 결과 비교
- 마음에 드는 기록의 모델을 앱(models/)에 다시 적용
을 할 수 있다. 학습 중인 기록을 고르면 2초마다 자동으로 새로 고친다.
"""
import json
import os
import shutil
import subprocess
import sys
import tkinter as tk
from pathlib import Path
from tkinter import messagebox, ttk

import charts
from charts import BG, C_BATCH, C_TRAIN, C_VAL, FONT, PALETTE, PANEL, TEXT
import runs_info
from nets import ARCH_LABEL
from runs_info import run_label
from solver import MODEL_DIR

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
STATUS_KO = {"running": "학습 중", "done": "완료", "stopped": "중지됨", "error": "오류", "imported": "기존 모델"}


def load_runs():
    """최신 기록이 위로 오도록. 각 기록에는 count(누적 학습 횟수), total_epochs(누적 epoch)가 붙어 있다."""
    return list(reversed(runs_info.load_runs()))


def base_epochs(h):
    return (h.get("base") or {}).get("total_epochs", 0)


def epoch_text(h):
    """누적 epoch (학습 중이면 '현재/목표')"""
    if h.get("status") == "running":
        goal = base_epochs(h) + ((h.get("settings") or {}).get("epochs") or 0)
        return f"{h['total_epochs']}/{goal}"
    return str(h["total_epochs"])


def pct(v):
    return "—" if v is None else f"{v:.1%}"


class Viewer:
    def __init__(self, root):
        self.root = root
        root.title("AI 학습 기록 보기")
        root.configure(bg=PANEL)
        root.geometry("1240x800")
        root.minsize(1000, 640)
        self.runs, self.cur = [], None
        self.view_epoch = None      # 재생 중 보여줄 마지막 epoch (None = 전체)
        self._play_job = None
        style = ttk.Style()
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass
        style.configure("Treeview", background=BG, fieldbackground=BG, foreground=TEXT, rowheight=24,
                        font=(FONT, 9))
        style.configure("Treeview.Heading", font=(FONT, 9, "bold"))
        style.map("Treeview", background=[("selected", "#3b7ded")])
        style.configure("TNotebook", background=PANEL, borderwidth=0)
        style.configure("TNotebook.Tab", font=(FONT, 10), padding=(14, 4))
        self._build_ui()
        self.refresh(select_first=True)
        root.after(2000, self._auto_refresh)

    # ---------------- UI ----------------
    def _build_ui(self):
        r = self.root
        left = tk.Frame(r, bg=PANEL, padx=10, pady=10)
        left.pack(side="left", fill="y")
        tk.Label(left, text="학습 기록 목록", bg=PANEL, fg=TEXT, font=(FONT, 11, "bold")).pack(anchor="w")
        cols = ("status", "epochs", "cnn", "p3", "p4")
        self.tree = ttk.Treeview(left, columns=cols, show="tree headings", height=22, selectmode="browse")
        self.tree.heading("#0", text="누적 학습 횟수")
        self.tree.column("#0", width=150)
        for c, t, w in zip(cols, ("상태", "누적 epoch", "CNN 검증", "3×3", "4×4"), (64, 64, 70, 56, 56)):
            self.tree.heading(c, text=t)
            self.tree.column(c, width=w, anchor="center")
        self.tree.pack(fill="y", expand=True, pady=6)
        self.tree.bind("<<TreeviewSelect>>", lambda e: self.on_select())

        btn = dict(bg="#444444", fg="white", bd=0, padx=8, pady=5, font=(FONT, 9), cursor="hand2",
                   activebackground="#555555", activeforeground="white")
        tk.Button(left, text="↻ 새로 고침", command=self.refresh, **btn).pack(fill="x", pady=2)
        tk.Button(left, text="📂 기록 폴더 열기", command=self.open_folder, **btn).pack(fill="x", pady=2)
        tk.Button(left, text="✔ 이 기록의 모델을 앱에 적용", command=self.apply_model, **btn).pack(fill="x", pady=2)
        tk.Button(left, text="🧠 새로 학습하기 (학습 화면)", command=lambda: self.launch("train_gui.py"),
                  **btn).pack(fill="x", pady=2)
        tk.Button(left, text="🤖 CAPTCHA 앱 실행", command=lambda: self.launch("app.py"), **btn).pack(fill="x", pady=2)
        self.lbl_models = tk.Label(left, text="", bg=PANEL, fg="#999999", font=(FONT, 8), justify="left",
                                   wraplength=430, anchor="w")
        self.lbl_models.pack(fill="x", pady=(6, 0))

        right = tk.Frame(r, bg=PANEL, padx=6, pady=10)
        right.pack(side="left", fill="both", expand=True)
        self.lbl_title = tk.Label(right, text="", bg=PANEL, fg=TEXT, font=(FONT, 12, "bold"), anchor="w")
        self.lbl_title.pack(fill="x")
        self.nb = ttk.Notebook(right)
        self.nb.pack(fill="both", expand=True, pady=(6, 0))

        # 탭 1: 그래프 + 재생
        t1 = tk.Frame(self.nb, bg=PANEL)
        self.nb.add(t1, text="그래프 / 과정 재생")
        play = tk.Frame(t1, bg=PANEL, pady=6)
        play.pack(fill="x")
        self.btn_play = tk.Button(play, text="▶ 재생", command=self.toggle_play, **btn)
        self.btn_play.pack(side="left", padx=(0, 8))
        tk.Label(play, text="epoch", bg=PANEL, fg=TEXT, font=(FONT, 9)).pack(side="left")
        self.scale = tk.Scale(play, from_=1, to=1, orient="horizontal", bg=PANEL, fg=TEXT, highlightthickness=0,
                              troughcolor="#444444", length=420, command=self.on_scale, showvalue=True)
        self.scale.pack(side="left", padx=6)
        self.lbl_play = tk.Label(play, text="", bg=PANEL, fg=TEXT, font=(FONT, 9), anchor="w")
        self.lbl_play.pack(side="left", padx=8, fill="x", expand=True)
        g = tk.Frame(t1, bg=PANEL)
        g.pack(fill="both", expand=True)
        for i in range(2):
            g.columnconfigure(i, weight=1)
            g.rowconfigure(i, weight=1)
        self.cv_loss = tk.Canvas(g, bg=BG, highlightthickness=0, width=440, height=280)
        self.cv_acc = tk.Canvas(g, bg=BG, highlightthickness=0, width=440, height=280)
        self.cv_thr = tk.Canvas(g, bg=BG, highlightthickness=0, width=440, height=240)
        self.cv_lr = tk.Canvas(g, bg=BG, highlightthickness=0, width=440, height=240)
        self.cv_loss.grid(row=0, column=0, sticky="nsew", padx=(0, 4), pady=(0, 4))
        self.cv_acc.grid(row=0, column=1, sticky="nsew", padx=(4, 0), pady=(0, 4))
        self.cv_thr.grid(row=1, column=0, sticky="nsew", padx=(0, 4), pady=(4, 0))
        self.cv_lr.grid(row=1, column=1, sticky="nsew", padx=(4, 0), pady=(4, 0))

        # 탭 2: 요약
        t2 = tk.Frame(self.nb, bg=PANEL)
        self.nb.add(t2, text="결과 요약")
        self.txt_sum = self._text(t2, font=("Consolas", 10))

        # 탭 3: 로그
        t3 = tk.Frame(self.nb, bg=PANEL)
        self.nb.add(t3, text="학습 로그")
        self.txt_log = self._text(t3, font=("Consolas", 9))

        # 탭 4: 비교
        t4 = tk.Frame(self.nb, bg=PANEL)
        self.nb.add(t4, text="기록 비교")
        t4.rowconfigure(0, weight=1)
        t4.columnconfigure(0, weight=1)
        self.cv_cmp = tk.Canvas(t4, bg=BG, highlightthickness=0, width=800, height=360)
        self.cv_cmp.grid(row=0, column=0, sticky="nsew", pady=(6, 6))
        self.txt_cmp = tk.Text(t4, bg=BG, fg=TEXT, font=("Consolas", 10), height=10, bd=0)
        self.txt_cmp.grid(row=1, column=0, sticky="nsew")

        for cv in (self.cv_loss, self.cv_acc, self.cv_thr, self.cv_lr, self.cv_cmp):
            cv.bind("<Configure>", lambda e: self.root.after_idle(self.draw))

    def _text(self, parent, font):
        f = tk.Frame(parent, bg=PANEL)
        f.pack(fill="both", expand=True, pady=6)
        t = tk.Text(f, bg=BG, fg=TEXT, font=font, bd=0, wrap="none", padx=10, pady=8)
        sb = tk.Scrollbar(f, command=t.yview)
        t.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        t.pack(side="left", fill="both", expand=True)
        return t

    # ---------------- 데이터 ----------------
    def refresh(self, select_first=False):
        keep = self.cur["id"] if self.cur else None
        self.runs = load_runs()
        self.tree.delete(*self.tree.get_children())
        for h in self.runs:
            res = h.get("result") or {}
            ep = h.get("epochs") or []
            cnn = h.get("cnn_val_acc") or (ep[-1]["val_acc"] if ep else None)
            name = "누적 0회 (기존 모델)" if h["count"] == 0 else f"누적 {h['count']}회  {h['id'][5:16]}"
            self.tree.insert("", "end", iid=h["id"], text=name, values=(
                STATUS_KO.get(h.get("status"), h.get("status")), epoch_text(h), pct(cnn),
                pct(res.get("val_pass_3x3")), pct(res.get("val_pass_4x4"))))
        meta = MODEL_DIR / "meta.json"
        if meta.exists():
            import datetime as dt
            t = dt.datetime.fromtimestamp(meta.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            self.lbl_models.config(text=f"현재 앱이 쓰는 모델(models/): {t} 저장본")
        target = keep if keep and self.tree.exists(keep) else (self.runs[0]["id"] if self.runs and select_first else None)
        if target:
            self.tree.selection_set(target)
            self.tree.see(target)
            self.on_select()
        elif not self.runs:
            self.lbl_title.config(text="아직 저장된 학습 기록이 없습니다.  'py train_gui.py' 로 학습하면 여기에 쌓입니다.")
        self.draw_compare()

    def _auto_refresh(self):
        if self.cur and self.cur.get("status") == "running":
            self.refresh()
        self.root.after(2000, self._auto_refresh)

    def on_select(self):
        sel = self.tree.selection()
        if not sel:
            return
        h = next((x for x in self.runs if x["id"] == sel[0]), None)
        if h is None:
            return
        changed = not self.cur or self.cur["id"] != h["id"]
        self.cur = h
        n = len(h.get("epochs") or [])
        self.scale.config(to=max(n, 1))
        if changed:
            self.stop_play()
            self.view_epoch = None
            self.scale.set(max(n, 1))
            self._load_log()
        elif h.get("status") == "running":
            self.scale.set(max(n, 1))
            self._load_log()
        st = STATUS_KO.get(h.get("status"), h.get("status"))
        self.lbl_title.config(text=f"{run_label(h)}   [{st}]   {h['id']}")
        self._fill_summary()
        self.draw()

    def _load_log(self):
        f = self.cur["_dir"] / "log.txt"
        self.txt_log.delete("1.0", "end")
        self.txt_log.insert("1.0", f.read_text(encoding="utf-8") if f.exists() else
                            (self.cur.get("note") or "로그 파일이 없습니다."))
        self.txt_log.see("end")

    def _fill_summary(self):
        h = self.cur
        res = h.get("result") or {}
        s = h.get("settings") or {}
        L = []
        L.append(f"누적 학습    {h['count']}회 · {h['total_epochs']} epoch")
        b = h.get("base")
        if h["count"] > 0:
            if b:
                L.append(f"시작 모델    누적 {b['count']}회 · {b['total_epochs']} epoch 모델 ({b.get('id') or b.get('dir')})에서 이어서 "
                         f"+{len(h.get('epochs') or [])} epoch")
            else:
                L.append(f"시작 모델    처음부터 새로 (무작위 가중치) +{len(h.get('epochs') or [])} epoch")
        L.append(f"기록 ID      {h['id']}")
        L.append(f"상태         {STATUS_KO.get(h.get('status'), h.get('status'))}")
        if h.get("note"):
            L.append(f"설명         {h['note']}")
        L.append(f"시작 / 종료  {h.get('started') or '—'}  /  {h.get('finished') or '—'}")
        if h.get("minutes"):
            L.append(f"소요 시간    {h['minutes']:.1f}분")
        if h["count"] > 0:
            L.append(f"모델 종류    {ARCH_LABEL.get(s.get('arch', 'cnn'), '?')}")
            L.append(f"설정         epoch {s.get('epochs')}, 배치 {s.get('batch', '—')}, 학습률 {s.get('lr', '—')}, "
                 f"데이터 {s.get('data')}, 앱에 적용 {s.get('apply_to_app', '—')}")
        ds = h.get("dataset")
        if ds:
            L.append(f"데이터       학습 {ds['n_train']}장 / 검증 {ds['n_val']}장 / 문제용 {ds['n_pool']}장")
            L.append(f"클래스       {', '.join(ds['classes'])}")
        L.append("")
        L.append("■ 1) 신경망 — epoch별 기록")
        ep = h.get("epochs") or []
        if ep:
            L.append("  epoch   손실    학습정확도  검증정확도   학습률     시간")
            for e in ep:
                L.append(f"  {e['epoch']:>4}   {e['loss']:.3f}    {e['train_acc']:6.1%}     {e['val_acc']:6.1%}   "
                         f"{e['lr']:.6f}  {e['seconds']:5.1f}s")
            best = max(ep, key=lambda e: e["val_acc"])
            L.append(f"  → 최고 검증 정확도 {best['val_acc']:.1%} (epoch {best['epoch']})")
        L.append(f"  최종 신경망 검증 정확도: {pct(h.get('cnn_val_acc'))}")
        L.append("")
        L.append("■ 2) SVM")
        for r in h.get("svm") or []:
            L.append(f"  C={r['C']:<5g} 검증 정확도 {r['acc']:.1%}   평균 마진 2/||w|| = {r['margin']:.3f}")
        if h.get("svm_best"):
            L.append(f"  → C={h['svm_best']['C']:g} 선택")
        elif res.get("svm_val_acc") is not None:
            L.append(f"  정확도 {pct(res.get('svm_val_acc'))} (C={res.get('svm_C')})")
        L.append("")
        L.append("■ 3) K-means")
        km = h.get("kmeans") or {}
        if km.get("purity") is not None:
            it = f"{km['n_iter']}번 반복 후 수렴, " if km.get("n_iter") else ""
            L.append(f"  {it}군집 순도 {km['purity']:.1%}")
        L.append("")
        L.append("■ 4) CAPTCHA 임계값 조정")
        for m in ("3x3", "4x4"):
            t = (h.get("threshold") or {}).get(m)
            if t:
                L.append(f"  {m}: 임계값 {t['thr']:.2f} → 검증 CAPTCHA 통과율 {t['acc']:.1%}")
            elif res.get(f"threshold_{m}") is not None:
                L.append(f"  {m}: 임계값 {res[f'threshold_{m}']:.2f} → 통과율 {pct(res.get(f'val_pass_{m}'))}")
        if h.get("error"):
            L += ["", "■ 오류", h["error"]]
        self.txt_sum.delete("1.0", "end")
        self.txt_sum.insert("1.0", "\n".join(L))

    # ---------------- 그래프 ----------------
    def draw(self):
        h = self.cur
        if not h:
            return
        ep_all = h.get("epochs") or []
        upto = self.view_epoch if self.view_epoch is not None else len(ep_all)
        ep = [e for e in ep_all if e["epoch"] <= upto]
        bl = [tuple(p) for p in (h.get("batch_loss") or []) if p[0] <= upto]
        if len(bl) > 600:
            k = len(bl) // 600 + 1
            bl = [(bl[i][0], sum(p[1] for p in bl[i:i + k]) / len(bl[i:i + k])) for i in range(0, len(bl), k)]
        xmax = max((h.get("settings") or {}).get("epochs") or 1, len(ep_all), 1)
        empty = h.get("note") or "epoch 기록이 없습니다"
        charts.draw_chart(self.cv_loss, [
            {"points": bl, "color": C_BATCH, "width": 1, "label": "배치별 손실", "dots": False},
            {"points": [(e["epoch"], e["loss"]) for e in ep], "color": C_TRAIN, "width": 3, "label": "epoch 평균"},
        ], title="손실 (낮을수록 좋음)", xlabel="epoch", xlim=(0, xmax), empty_text=empty)
        charts.draw_chart(self.cv_acc, [
            {"points": [(e["epoch"], e["train_acc"]) for e in ep], "color": C_TRAIN, "width": 3, "label": "학습"},
            {"points": [(e["epoch"], e["val_acc"]) for e in ep], "color": C_VAL, "width": 3, "label": "검증"},
        ], title="CNN 정확도", xlabel="epoch", xlim=(0, xmax), ylim=(0, 1), percent=True, empty_text=empty)
        charts.draw_chart(self.cv_lr, [
            {"points": [(e["epoch"], e["lr"]) for e in ep], "color": "#b39ddb", "width": 2, "label": "학습률"},
        ], title="학습률 (코사인 감소)", xlabel="epoch", xlim=(0, xmax), empty_text=empty)
        ser = []
        show_thr = self.view_epoch is None or self.view_epoch >= len(ep_all)
        for m, col in (("3x3", C_TRAIN), ("4x4", C_VAL)):
            t = (h.get("threshold") or {}).get(m)
            if t and show_thr:
                ser.append({"points": [tuple(p) for p in t["curve"]], "color": col, "width": 2, "label": m,
                            "marker": (t["thr"], t["acc"])})
        charts.draw_chart(self.cv_thr, ser, title="임계값별 CAPTCHA 통과율 (○ = 선택값)", xlabel="임계값",
                          ylim=(0, 1), percent=True, empty_text="임계값 조정 기록이 없습니다")
        if ep:
            e = ep[-1]
            self.lbl_play.config(text=f"epoch {e['epoch']}:  손실 {e['loss']:.3f}   학습 {e['train_acc']:.1%}   "
                                      f"검증 {e['val_acc']:.1%}")
        else:
            self.lbl_play.config(text="")
        self.draw_compare()

    def draw_compare(self):
        runs = [h for h in reversed(self.runs) if h.get("epochs")]
        ser = []
        for i, h in enumerate(runs[-len(PALETTE):]):
            ser.append({"points": [(base_epochs(h) + e["epoch"], e["val_acc"]) for e in h["epochs"]],
                        "color": PALETTE[i % len(PALETTE)], "width": 3 if self.cur and h["id"] == self.cur["id"] else 2,
                        "label": f"{ARCH_LABEL.get((h.get('settings') or {}).get('arch', 'cnn'), '?')} {h['count']}회"})
        charts.draw_chart(self.cv_cmp, ser, title="기록별 CNN 검증 정확도 비교 (가로축 = 누적 epoch, 이어서 학습한 것은 이어서 그려짐)",
                          xlabel="누적 epoch", ylim=(0, 1),
                          percent=True, empty_text="비교할 epoch 기록이 없습니다")
        L = ["누적    기록                  상태    누적epoch CNN검증   SVM     K-means  3×3통과  4×4통과  소요"]
        for h in self.runs:
            res = h.get("result") or {}
            ep = h.get("epochs") or []
            L.append(f"{h['count']:>2}회  {h['id']:<21} {STATUS_KO.get(h.get('status'), ''):<6}  {epoch_text(h):>5}  "
                     f"{pct(h.get('cnn_val_acc') or (ep[-1]['val_acc'] if ep else None)):>7}  "
                     f"{pct(res.get('svm_val_acc')):>6}  {pct(res.get('kmeans_purity')):>7}  "
                     f"{pct(res.get('val_pass_3x3')):>7}  {pct(res.get('val_pass_4x4')):>7}  "
                     f"{(str(round(h['minutes'], 1)) + '분') if h.get('minutes') else '—'}")
        self.txt_cmp.delete("1.0", "end")
        self.txt_cmp.insert("1.0", "\n".join(L))

    # ---------------- 재생 ----------------
    def on_scale(self, v):
        if not self.cur:
            return
        n = len(self.cur.get("epochs") or [])
        v = int(float(v))
        self.view_epoch = None if v >= n else v
        self.draw()

    def toggle_play(self):
        if self._play_job:
            self.stop_play()
            return
        n = len((self.cur or {}).get("epochs") or [])
        if n == 0:
            return
        self.btn_play.config(text="■ 멈춤")
        self.scale.set(1)
        self._play_step(1, n)

    def _play_step(self, k, n):
        self.scale.set(k)
        self.on_scale(k)
        if k < n:
            self._play_job = self.root.after(500, self._play_step, k + 1, n)
        else:
            self.stop_play()

    def stop_play(self):
        if self._play_job:
            self.root.after_cancel(self._play_job)
        self._play_job = None
        self.btn_play.config(text="▶ 재생")

    # ---------------- 버튼 ----------------
    def open_folder(self):
        target = self.cur["_dir"] if self.cur else RUNS_DIR
        target.mkdir(parents=True, exist_ok=True)
        os.startfile(str(target))

    def apply_model(self):
        h = self.cur
        if not h:
            return
        src = h["_dir"] / "model"
        if not (src / "cnn.npz").exists():
            messagebox.showwarning("모델 없음", "이 기록에는 저장된 모델이 없습니다.\n(학습이 끝까지 완료된 기록만 적용할 수 있습니다)")
            return
        if not messagebox.askyesno("모델 적용", f"'{h['id']}' 기록의 모델로 models/ 폴더를 바꿀까요?\n"
                                              "다음에 CAPTCHA 앱을 실행하면 이 모델로 문제를 풉니다."):
            return
        MODEL_DIR.mkdir(exist_ok=True)
        for f in src.iterdir():
            shutil.copy2(f, MODEL_DIR / f.name)
        self.refresh()
        messagebox.showinfo("완료", "적용했습니다. CAPTCHA 앱을 (다시) 실행하면 이 모델을 씁니다.")

    def launch(self, script):
        subprocess.Popen([sys.executable, str(ROOT / script)], cwd=str(ROOT))


def main():
    root = tk.Tk()
    Viewer(root)
    root.mainloop()


if __name__ == "__main__":
    main()
