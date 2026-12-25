"""모델 선택 창 (app.py, train_gui.py 공용).

- 창을 열 때마다 runs/ 를 새로 읽으므로, 새로 학습한 모델은 따로 등록하지 않아도 바로 나타난다.
- 기존 모델(누적 0회)은 항상 맨 위에 고정.
- 그 아래는 [최신순] 또는 [CNN 정확도순]으로 정렬.
- ★ = 앱에 적용된 모델(models/),  ▶ = 지금 사용/선택 중인 모델
- 더블클릭 또는 [선택] 으로 고른다.

    entry = pick_model(root, current_dir)            # 고른 모델 dict, 취소하면 None
    entry = pick_model(root, current_dir, allow_scratch=True)   # '처음부터 새로' 를 고르면 "scratch"
"""
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import runs_info

BG = "#1e1e1e"
PANEL = "#2b2b2b"
TEXT = "#dddddd"
FONT = "맑은 고딕"
SCRATCH = "scratch"


def _pct(v):
    return "—" if v is None else f"{v:.1%}"


def pick_model(parent, current_dir=None, allow_scratch=False, title="AI 모델 선택"):
    win = tk.Toplevel(parent)
    win.title(title)
    win.configure(bg=PANEL)
    win.geometry("760x460")
    win.minsize(600, 300)
    win.transient(parent)
    result = {"value": None}
    sort_var = tk.StringVar(value="time")
    cur = Path(current_dir).resolve() if current_dir else None

    style = ttk.Style(win)
    style.configure("Pick.Treeview", background=BG, fieldbackground=BG, foreground=TEXT, rowheight=26,
                    font=(FONT, 10))
    style.configure("Pick.Treeview.Heading", font=(FONT, 9, "bold"))
    style.map("Pick.Treeview", background=[("selected", "#3b7ded")])

    top = tk.Frame(win, bg=PANEL, padx=10, pady=8)
    top.pack(fill="x")
    tk.Label(top, text="정렬", bg=PANEL, fg=TEXT, font=(FONT, 10)).pack(side="left")
    for val, txt in (("time", "최신순"), ("cnn", "CNN 정확도순")):
        tk.Radiobutton(top, text=txt, value=val, variable=sort_var, command=lambda: fill(),
                       bg=PANEL, fg=TEXT, selectcolor="#444444", activebackground=PANEL,
                       activeforeground="white", font=(FONT, 10)).pack(side="left", padx=6)
    btn = dict(bg="#444444", fg="white", bd=0, padx=10, pady=3, font=(FONT, 9), cursor="hand2",
               activebackground="#555555", activeforeground="white")
    tk.Button(top, text="↻ 새로 고침", command=lambda: fill(), **btn).pack(side="right")
    lbl_info = tk.Label(top, text="", bg=PANEL, fg="#999999", font=(FONT, 9))
    lbl_info.pack(side="right", padx=10)

    cols = ("model", "cnn", "p3", "p4", "time")
    tree = ttk.Treeview(win, columns=cols, show="tree headings", style="Pick.Treeview", selectmode="browse")
    tree.heading("#0", text="")
    tree.column("#0", width=44, stretch=False, anchor="center")
    for c, t, w in zip(cols, ("모델 (누적 학습 횟수 · 누적 epoch)", "CNN 정확도", "3×3 통과", "4×4 통과", "학습 완료 시각"),
                       (290, 90, 80, 80, 140)):
        tree.heading(c, text=t)
        tree.column(c, width=w, anchor="w" if c == "model" else "center")
    sb = tk.Scrollbar(win, command=tree.yview)
    tree.configure(yscrollcommand=sb.set)
    tree.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=(0, 10))
    sb.pack(side="left", fill="y", pady=(0, 10), padx=(0, 4))

    side = tk.Frame(win, bg=PANEL, padx=8)
    side.pack(side="left", fill="y")
    tk.Label(side, text="★ 앱에 적용된 모델\n▶ 지금 선택된 모델", bg=PANEL, fg="#999999", font=(FONT, 8),
             justify="left").pack(anchor="w", pady=(0, 10))
    entries = {}

    def fill():
        tree.delete(*tree.get_children())
        entries.clear()
        all_e = runs_info.model_entries()
        pinned = [e for e in all_e if e["baseline"]]
        rest = [e for e in all_e if not e["baseline"]]
        if sort_var.get() == "cnn":
            rest.sort(key=lambda e: (e["cnn"] is not None, e["cnn"] or 0, e["time"]), reverse=True)
        else:
            rest.sort(key=lambda e: e["time"], reverse=True)
        sel = None
        if allow_scratch:
            tree.insert("", "end", iid=SCRATCH, text="", values=("처음부터 새로 (무작위 가중치에서 시작)", "", "", "", ""),
                        tags=("pin",))
            if cur is None:
                sel = SCRATCH
        for e in pinned + rest:
            mark = ("★" if e["applied"] else "") + ("▶" if cur and e["dir"].resolve() == cur else "")
            iid = e["id"]
            entries[iid] = e
            tree.insert("", "end", iid=iid, text=mark,
                        values=(e["label"], _pct(e["cnn"]), _pct(e["p3"]), _pct(e["p4"]),
                                "—" if e["baseline"] else e["time"]),
                        tags=("pin",) if e["baseline"] else ())
            if cur and sel is None and e["dir"].resolve() == cur:
                sel = iid
        if cur and sel is None and cur == runs_info.MODEL_DIR.resolve():  # models/ 를 쓰는 중이면 그와 같은 모델
            sel = next((i for i, e in entries.items() if e["applied"]), None)
        tree.tag_configure("pin", background="#26323f")
        n = len(rest)
        lbl_info.config(text=f"학습한 모델 {n}개 + 기존 모델")
        target = sel or (tree.get_children()[0] if tree.get_children() else None)
        if target:
            tree.selection_set(target)
            tree.see(target)

    def choose(_ev=None):
        s = tree.selection()
        if not s:
            return
        result["value"] = SCRATCH if s[0] == SCRATCH else entries[s[0]]
        win.destroy()

    tk.Button(side, text="✔ 선택", command=choose, bg="#3b7ded", fg="white", bd=0, padx=16, pady=6,
              font=(FONT, 10, "bold"), cursor="hand2").pack(fill="x", pady=2)
    tk.Button(side, text="취소", command=win.destroy, **btn).pack(fill="x", pady=2)
    tree.bind("<Double-1>", choose)
    tree.bind("<Return>", choose)
    win.bind("<Escape>", lambda e: win.destroy())

    fill()
    win.grab_set()
    win.focus_set()
    parent.wait_window(win)
    return result["value"]
