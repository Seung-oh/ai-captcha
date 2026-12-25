"""학습 과정을 화면으로 보면서 학습시키는 프로그램 + 학습 기록 저장.

    py train_gui.py                  # 화면을 열고 [학습 시작] 버튼으로 시작
    py train_gui.py --start          # 화면을 열자마자 바로 학습 시작
    py train_gui.py --epochs 30      # epoch 기본값 변경
    py train_gui.py --start --repeat 2 --lr 0.0005   # 앱 적용 모델에서 이어서 2번 연달아 반복 학습
    py train_gui.py --scratch        # 시작 모델을 '처음부터 새로'로
    py train_gui.py --arch gru       # 모델 종류 지정 (nets.py 참고, 시작 모델과 종류가 다르면 처음부터)

시작 모델은 [모델 선택…] 창에서 고른다 (기본값: 앱에 적용된 모델에서 이어서 학습).

학습할 때마다 runs/<날짜_시간>/ 폴더에 기록이 저장된다.
    history.json   epoch별 손실·정확도, 배치별 손실, SVM/K-means/임계값 결과 (학습 중에도 계속 갱신)
    log.txt        학습 로그 전체
    model/         이 학습으로 만든 모델 (cnn.npz, svm.npz, meta.json)
저장된 기록은  py history_viewer.py  로 언제든 다시 볼 수 있다.
"""
import argparse
import datetime as dt
import json
import queue
import shutil
import threading
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import messagebox, ttk

import charts
import nets
import runs_info
from model_picker import SCRATCH, pick_model
from charts import BG, C_BAD, C_BATCH, C_GOOD, C_TRAIN, C_VAL, FONT, PANEL, TEXT
from solver import MODEL_DIR
import train

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
BASELINE_DIR = RUNS_DIR / "0000_기존모델"

STAGES = ["데이터", "1 신경망", "2 SVM", "3 K-means", "4 임계값", "5 저장"]


def save_json(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(path)


def backup_baseline_model():
    """처음 실행할 때, 이미 있던 models/ 를 기록 목록에 '기존 모델'로 한 번 보관해 둔다."""
    if BASELINE_DIR.exists() or not (MODEL_DIR / "cnn.npz").exists():
        return
    (BASELINE_DIR / "model").mkdir(parents=True)
    for f in MODEL_DIR.iterdir():
        if f.is_file():
            shutil.copy2(f, BASELINE_DIR / "model" / f.name)
    meta = {}
    if (MODEL_DIR / "meta.json").exists():
        meta = json.loads((MODEL_DIR / "meta.json").read_text(encoding="utf-8"))
    save_json(BASELINE_DIR / "history.json", {
        "id": BASELINE_DIR.name, "status": "imported",
        "note": "학습 화면을 쓰기 전에 train.py로 만들어 둔 모델 (epoch별 기록 없음)",
        "started": dt.datetime.fromtimestamp((MODEL_DIR / "cnn.npz").stat().st_mtime).isoformat(timespec="seconds"),
        "settings": {"epochs": meta.get("epochs"), "data": meta.get("data")},
        "epochs": [], "batch_loss": [], "svm": [], "threshold": {},
        "cnn_val_acc": meta.get("cnn_val_acc"), "result": meta,
        "kmeans": {"purity": meta.get("kmeans_purity")},
    })


class Recorder:
    """학습 중 생기는 모든 값을 runs/<id>/history.json, log.txt 에 계속 저장한다."""

    def __init__(self, settings, base=None):
        self.id = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        self.dir = RUNS_DIR / self.id
        self.dir.mkdir(parents=True, exist_ok=True)
        self.lock = threading.Lock()
        self.h = {"id": self.id, "status": "running", "started": dt.datetime.now().isoformat(timespec="seconds"),
                  "finished": None, "settings": settings, "stages": [], "epochs": [], "batch_loss": [],
                  "svm": [], "threshold": {}, "kmeans": None, "cnn_val_acc": None, "result": None,
                  "base": base}  # base: 이어서 학습한 시작 모델 (None = 처음부터)
        self.log_f = open(self.dir / "log.txt", "a", encoding="utf-8")
        self.save()

    def log(self, line):
        with self.lock:
            if not self.log_f.closed:
                self.log_f.write(runs_info.hide_paths(line) + "\n")
                self.log_f.flush()

    def event(self, kind, kw):
        h = self.h
        with self.lock:
            if kind == "stage":
                h["stages"].append({"step": kw["step"], "name": kw["name"], "time": time.time()})
            elif kind == "dataset":
                h["dataset"] = kw
            elif kind == "batch":
                x = kw["epoch"] - 1 + kw["batch"] / kw["n_batches"]
                h["batch_loss"].append([round(x, 4), round(kw["loss"], 4)])
                return  # 배치마다 파일을 쓰지는 않고 epoch 끝에 함께 저장
            elif kind == "epoch":
                h["epochs"].append(kw)
            elif kind == "cnn_done":
                h["cnn_val_acc"] = kw["val_acc"]
            elif kind == "svm":
                h["svm"].append(kw)
            elif kind == "svm_done":
                h["svm_best"] = kw
            elif kind == "kmeans":
                h["kmeans"] = kw
            elif kind == "threshold":
                h["threshold"][kw["mode"]] = kw
            elif kind == "done":
                h["result"] = kw["meta"]
                h["minutes"] = kw["minutes"]
        self.save()

    def finish(self, status, error=None):
        with self.lock:
            if self.h["status"] != "running":
                return
            self.h["status"] = status
            self.h["finished"] = dt.datetime.now().isoformat(timespec="seconds")
            if error:
                self.h["error"] = error
        self.save()
        self.log_f.close()

    def save(self):
        with self.lock:
            save_json(self.dir / "history.json", self.h)


class TrainApp:
    def __init__(self, root, epochs=20, autostart=False, repeat=1, lr=None, scratch=False, arch=None):
        self.root = root
        self.repeat_left = max(repeat - 1, 0)  # 이번 학습 뒤에 이어서 더 할 횟수
        root.title("AI 학습 화면 - CNN · RNN · SVM · K-means")
        root.configure(bg=PANEL)
        root.geometry("1180x820")
        root.minsize(1130, 700)
        self.q = queue.Queue()
        self.worker = None
        self.stop_flag = threading.Event()
        self.rec = None
        self._reset_view_data()
        self._build_ui(epochs)
        if lr is not None:
            self.var_lr.set(str(lr))
        if scratch:
            self._load_base_choices(None)
        if arch:
            self.set_arch(arch)
        root.protocol("WM_DELETE_WINDOW", self.on_close)
        root.after(100, self._poll)
        root.after(300, self.redraw)
        backup_baseline_model()
        if autostart:
            root.after(600, self.start)

    def _reset_view_data(self):
        self.epochs, self.batch_loss, self.svm_rows, self.thr, self.res = [], [], [], {}, {}
        self.stage = -1
        self.epoch_total = 0
        self.t_start = None
        self.dirty = True

    # ---------------- UI ----------------
    def _build_ui(self, epochs):
        r = self.root
        lab = dict(bg=PANEL, fg=TEXT, font=(FONT, 10))

        top = tk.Frame(r, bg=PANEL, padx=12, pady=8)
        top.pack(fill="x")
        tk.Label(top, text="epoch", **lab).pack(side="left")
        self.var_epochs = tk.IntVar(value=epochs)
        tk.Spinbox(top, from_=1, to=200, width=5, textvariable=self.var_epochs).pack(side="left", padx=(4, 12))
        tk.Label(top, text="배치", **lab).pack(side="left")
        self.var_batch = tk.IntVar(value=64)
        tk.Spinbox(top, values=(16, 32, 64, 128, 256), width=5, textvariable=self.var_batch).pack(side="left", padx=(4, 12))
        self.var_batch.set(64)
        tk.Label(top, text="학습률", **lab).pack(side="left")
        self.var_lr = tk.StringVar(value="0.001")
        tk.Entry(top, width=7, textvariable=self.var_lr).pack(side="left", padx=(4, 12))
        tk.Label(top, text="모델 종류", **lab).pack(side="left")
        self.arch_names = {nets.ARCH_LABEL[a]: a for a in nets.ARCHS if a == nets.NUMPY_ARCH or nets.torch_available()}
        self.var_arch = tk.StringVar(value=nets.ARCH_LABEL[nets.default_arch()])
        self.cb_arch = ttk.Combobox(top, width=13, textvariable=self.var_arch, values=list(self.arch_names),
                                    state="readonly")
        self.cb_arch.pack(side="left", padx=(4, 12))
        self.cb_arch.bind("<<ComboboxSelected>>", lambda e: self.set_arch(self.arch()))
        self.var_apply = tk.BooleanVar(value=True)
        tk.Checkbutton(top, text="끝나면 앱(models/)에 바로 적용", variable=self.var_apply, bg=PANEL, fg=TEXT,
                       selectcolor="#444444", activebackground=PANEL, activeforeground="white",
                       font=(FONT, 9)).pack(side="left", padx=6)

        # 시작 모델 (반복 학습)
        row2 = tk.Frame(r, bg=PANEL, padx=12)
        row2.pack(fill="x", pady=(0, 6))
        tk.Label(row2, text="시작 모델", **lab).pack(side="left")
        self.lbl_base = tk.Label(row2, text="", bg=PANEL, fg="white", font=(FONT, 10), anchor="w")
        self.lbl_base.pack(side="left", padx=(6, 6))
        self.btn_base = tk.Button(row2, text="모델 선택…", font=(FONT, 9), bg="#444444", fg="white", bd=0, padx=8,
                                  activebackground="#555555", activeforeground="white", cursor="hand2",
                                  command=self.pick_base)
        self.btn_base.pack(side="left", padx=(0, 12))
        self.lbl_plan = tk.Label(row2, text="", bg=PANEL, fg="#90caf9", font=(FONT, 10, "bold"))
        self.lbl_plan.pack(side="left")
        self.var_epochs.trace_add("write", lambda *a: self._update_plan())
        self._load_base_choices()

        self.btn_start = tk.Button(top, text="▶ 학습 시작", font=(FONT, 10, "bold"), bg="#3b7ded", fg="white",
                                   bd=0, padx=14, pady=4, command=self.start, cursor="hand2")
        self.btn_start.pack(side="right", padx=4)
        self.btn_stop = tk.Button(top, text="■ 중지", font=(FONT, 10), bg="#555555", fg="white", bd=0,
                                  padx=12, pady=4, command=self.stop, state="disabled", cursor="hand2")
        self.btn_stop.pack(side="right", padx=4)
        tk.Button(top, text="📂 기록 보기", font=(FONT, 10), bg="#444444", fg="white", bd=0, padx=10, pady=4,
                  command=self.open_viewer, cursor="hand2").pack(side="right", padx=4)

        # 단계 표시
        st = tk.Frame(r, bg=PANEL, padx=12)
        st.pack(fill="x")
        self.stage_lbls = []
        for name in STAGES:
            l = tk.Label(st, text=name, bg="#3a3a3a", fg="#999999", font=(FONT, 9, "bold"), padx=12, pady=4)
            l.pack(side="left", padx=(0, 4))
            self.stage_lbls.append(l)
        self.lbl_stage = tk.Label(st, text="대기 중 — [▶ 학습 시작]을 누르세요", **lab)
        self.lbl_stage.pack(side="left", padx=10)

        # 진행 막대
        pg = tk.Frame(r, bg=PANEL, padx=12, pady=6)
        pg.pack(fill="x")
        pg.columnconfigure(1, weight=1)
        tk.Label(pg, text="전체 학습 진행", width=12, anchor="w", **lab).grid(row=0, column=0, sticky="w")
        self.pb_total = ttk.Progressbar(pg, maximum=1000)
        self.pb_total.grid(row=0, column=1, sticky="ew", pady=2)
        self.lbl_total = tk.Label(pg, text="", width=34, anchor="w", **lab)
        self.lbl_total.grid(row=0, column=2, sticky="w", padx=8)
        tk.Label(pg, text="이번 epoch", width=12, anchor="w", **lab).grid(row=1, column=0, sticky="w")
        self.pb_epoch = ttk.Progressbar(pg, maximum=1000)
        self.pb_epoch.grid(row=1, column=1, sticky="ew", pady=2)
        self.lbl_epoch = tk.Label(pg, text="", width=34, anchor="w", **lab)
        self.lbl_epoch.grid(row=1, column=2, sticky="w", padx=8)

        # 그래프 2개
        g = tk.Frame(r, bg=PANEL, padx=12)
        g.pack(fill="both", expand=True)
        g.columnconfigure(0, weight=1)
        g.columnconfigure(1, weight=1)
        g.rowconfigure(0, weight=1)
        self.cv_loss = tk.Canvas(g, bg=BG, highlightthickness=0, width=540, height=260)
        self.cv_loss.grid(row=0, column=0, sticky="nsew", padx=(0, 6), pady=4)
        self.cv_acc = tk.Canvas(g, bg=BG, highlightthickness=0, width=540, height=260)
        self.cv_acc.grid(row=0, column=1, sticky="nsew", padx=(6, 0), pady=4)

        # 아래: 로그 + 결과
        bot = tk.Frame(r, bg=PANEL, padx=12, pady=6)
        bot.pack(fill="both", expand=True)
        bot.columnconfigure(0, weight=3)
        bot.columnconfigure(1, weight=2)
        bot.rowconfigure(0, weight=1)
        lf = tk.Frame(bot, bg=PANEL)
        lf.grid(row=0, column=0, sticky="nsew", padx=(0, 6))
        self.txt = tk.Text(lf, bg=BG, fg=TEXT, font=("Consolas", 9), height=12, bd=0, wrap="none",
                           insertbackground=TEXT)
        sb = tk.Scrollbar(lf, command=self.txt.yview)
        self.txt.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y")
        self.txt.pack(side="left", fill="both", expand=True)

        rf = tk.Frame(bot, bg=PANEL)
        rf.grid(row=0, column=1, sticky="nsew", padx=(6, 0))
        self.lbl_result = tk.Label(rf, text="", bg=BG, fg=TEXT, font=(FONT, 10), justify="left", anchor="nw",
                                   padx=10, pady=8)
        self.lbl_result.pack(fill="x")
        self.cv_thr = tk.Canvas(rf, bg=BG, highlightthickness=0, width=400, height=150)
        self.cv_thr.pack(fill="both", expand=True, pady=(6, 0))

        self.lbl_saved = tk.Label(r, text="", bg=PANEL, fg="#999999", font=(FONT, 9), anchor="w", padx=12)
        self.lbl_saved.pack(fill="x", pady=(0, 6))
        for cv in (self.cv_loss, self.cv_acc, self.cv_thr):
            cv.bind("<Configure>", lambda e: self._mark_dirty())
        self._update_result_text()

    def _mark_dirty(self):
        self.dirty = True

    def _load_base_choices(self, base_dir=MODEL_DIR):
        """시작 모델 설정. 기본값 = 현재 앱에 적용된 모델(models/)에서 이어서 학습. None = 처음부터 새로."""
        backup_baseline_model()
        if base_dir is not None and not (Path(base_dir) / "cnn.npz").exists():
            base_dir = None
        self.base_sel = base_dir
        self._sync_arch()
        self._update_plan()

    def arch(self):
        return self.arch_names[self.var_arch.get()]

    def _sync_arch(self):
        """이어서 학습할 때는 시작 모델과 모델 종류가 같아야 하므로 종류 표시를 시작 모델에 맞춘다."""
        if self.base_sel is not None:
            label = nets.ARCH_LABEL[nets.file_arch(Path(self.base_sel) / "cnn.npz")]
            if label in self.arch_names:
                self.var_arch.set(label)
            else:  # PyTorch 모델인데 PyTorch가 없는 환경
                self.base_sel = None

    def set_arch(self, arch):
        """모델 종류를 바꾼다. 시작 모델과 종류가 다르면 이어서 할 수 없으므로 처음부터 새로 학습한다."""
        self.var_arch.set(nets.ARCH_LABEL[arch])
        if self.base_sel is not None and nets.file_arch(Path(self.base_sel) / "cnn.npz") != arch:
            self.base_sel = None
        self._update_plan()

    def pick_base(self):
        e = pick_model(self.root, self.base_sel, allow_scratch=True, title="이어서 학습할 시작 모델 선택")
        if e == SCRATCH:
            self.base_sel = None
        elif e:
            self.base_sel = e["dir"]
            self._sync_arch()
        self._update_plan()

    def _base(self):
        """(시작 모델 폴더 또는 None, 그 모델의 누적 횟수, 누적 epoch, 기록 id)"""
        d = self.base_sel
        if d is None:
            return None, 0, 0, None
        c, t, rid = runs_info.lineage(d)
        return d, c, t, rid

    def _update_plan(self):
        try:
            ep = int(self.var_epochs.get())
        except (ValueError, tk.TclError):
            return
        d, c, t, _ = self._base()
        if d is None:
            self.lbl_base.config(text="처음부터 새로 (무작위 가중치)")
        else:
            where = "앱 적용 모델 (models/)" if Path(d).resolve() == MODEL_DIR.resolve() else Path(d).parent.name
            self.lbl_base.config(text=f"{runs_info.count_label(c, t)}  [{where}]에서 이어서")
        rep = f"   (남은 반복 {self.repeat_left}번)" if getattr(self, "repeat_left", 0) else ""
        self.lbl_plan.config(text=f"→ 끝나면 {runs_info.count_label(c + 1, t + ep)}{rep}")

    # ---------------- 학습 시작/중지 ----------------
    def start(self):
        if self.worker and self.worker.is_alive():
            return
        try:
            settings = {"epochs": int(self.var_epochs.get()), "batch": int(self.var_batch.get()),
                        "lr": float(self.var_lr.get()), "data": "cifar100", "arch": self.arch(),
                        "apply_to_app": bool(self.var_apply.get())}
        except (ValueError, tk.TclError):
            messagebox.showerror("설정 오류", "epoch, 배치, 학습률 값을 확인하세요.")
            return
        base_dir, bc, bt, bid = self._base()
        settings["base_model"] = runs_info.hide_paths(base_dir) if base_dir else None
        base = {"id": bid, "dir": settings["base_model"], "count": bc, "total_epochs": bt} if base_dir else None
        self.target = runs_info.count_label(bc + 1, bt + settings["epochs"])
        self._reset_view_data()
        self.epoch_total = settings["epochs"]
        self.t_start = time.time()
        self.txt.delete("1.0", "end")
        self.stop_flag.clear()
        self.rec = Recorder(settings, base)
        self.base_dir = base_dir
        self.root.title(f"AI 학습 화면 - {self.target} 모델 만드는 중")
        self.lbl_saved.config(text=f"{self.target} · 기록 저장 위치: {self.rec.dir}   (학습 중에도 계속 저장됩니다)")
        self.btn_start.config(state="disabled")
        self.btn_stop.config(state="normal")
        self._update_result_text()
        self.worker = threading.Thread(target=self._work, args=(settings, self.rec), daemon=True)
        self.worker.start()

    def stop(self):
        if self.worker and self.worker.is_alive():
            self.stop_flag.set()
            self.lbl_stage.config(text="중지 요청됨 — 현재 배치가 끝나면 멈춥니다...")

    def _work(self, s, rec):
        def log(line=""):
            rec.log(line)
            self.q.put(("log", {"line": line}))

        def event(kind, **kw):
            if self.stop_flag.is_set():
                raise train.StopTraining()
            rec.event(kind, kw)
            self.q.put((kind, kw))

        save_dirs = [rec.dir / "model"] + ([MODEL_DIR] if s["apply_to_app"] else [])
        try:
            log(f"학습 시작: {rec.id}  목표 {self.target}  설정 {s}")
            train.run_training("cifar100", None, s["epochs"], s["batch"], s["lr"],
                               log=log, event=event, save_dirs=save_dirs,
                               init_model_dir=self.base_dir, run_id=rec.id, arch=s["arch"])
            rec.finish("done")
            self.q.put(("finished", {"status": "done"}))
        except train.StopTraining:
            log("\n■ 사용자가 학습을 중지했습니다. (모델은 저장하지 않음, 여기까지의 기록은 저장됨)")
            rec.finish("stopped")
            self.q.put(("finished", {"status": "stopped"}))
        except Exception:
            err = runs_info.hide_paths(traceback.format_exc())
            log("\n오류 발생:\n" + err)
            rec.finish("error", err)
            self.q.put(("finished", {"status": "error"}))

    # ---------------- 이벤트 처리 (메인 스레드) ----------------
    def _poll(self):
        try:
            for _ in range(500):
                kind, kw = self.q.get_nowait()
                self._handle(kind, kw)
        except queue.Empty:
            pass
        self.root.after(100, self._poll)

    def _handle(self, kind, kw):
        if kind == "log":
            self.txt.insert("end", kw["line"] + "\n")
            self.txt.see("end")
        elif kind == "stage":
            self.stage = kw["step"]
            self.lbl_stage.config(text=f"진행 중: {kw['name']}")
            for i, l in enumerate(self.stage_lbls):
                if i < self.stage:
                    l.config(bg="#2e7d32", fg="white")
                elif i == self.stage:
                    l.config(bg="#3b7ded", fg="white")
                else:
                    l.config(bg="#3a3a3a", fg="#999999")
            if self.stage >= 2:
                self.pb_total["value"] = 1000
                self.pb_epoch["value"] = 1000
        elif kind == "batch":
            self.batch_loss.append((kw["epoch"] - 1 + kw["batch"] / kw["n_batches"], kw["loss"]))
            frac = kw["batch"] / kw["n_batches"]
            self.pb_epoch["value"] = frac * 1000
            done = (kw["epoch"] - 1 + frac) / max(self.epoch_total, 1)
            self.pb_total["value"] = done * 1000
            self.lbl_epoch.config(text=f"epoch {kw['epoch']}  배치 {kw['batch']}/{kw['n_batches']}  "
                                       f"손실 {kw['loss']:.3f}")
            el = time.time() - self.t_start
            eta = el / done * (1 - done) if done > 0.005 else 0
            self.lbl_total.config(text=f"{done:.0%}   경과 {el / 60:.1f}분   남은 시간 약 {eta / 60:.1f}분")
            self.dirty = True
        elif kind == "epoch":
            self.epochs.append(kw)
            self.dirty = True
            self._update_result_text()
        elif kind in ("cnn_done", "svm_done", "kmeans", "done"):
            self.res[kind] = kw
            self._update_result_text()
        elif kind == "svm":
            self.svm_rows.append(kw)
            self._update_result_text()
        elif kind == "threshold":
            self.thr[kw["mode"]] = kw
            self.dirty = True
            self._update_result_text()
        elif kind == "finished":
            self.btn_start.config(state="normal")
            self.btn_stop.config(state="disabled")
            st = kw["status"]
            if st == "done":
                for l in self.stage_lbls:
                    l.config(bg="#2e7d32", fg="white")
                where = "앱(models/)에도 적용됨" if self.rec.h["settings"]["apply_to_app"] else "앱에는 적용 안 함"
                self.lbl_stage.config(text=f"✔ {self.target} 모델 완성 — {where}", fg=C_GOOD)
            elif st == "stopped":
                self.lbl_stage.config(text="■ 중지됨 (여기까지의 기록은 저장됨)", fg=C_BAD)
            else:
                self.lbl_stage.config(text="✘ 오류로 멈춤 — 로그를 확인하세요", fg=C_BAD)
            self.lbl_saved.config(text=f"기록 저장 완료: {self.rec.dir}   →  py history_viewer.py 로 다시 볼 수 있습니다")
            if st == "done":  # 다음 학습은 방금 만든 모델에서 이어서 (반복 학습)
                self._load_base_choices(self.rec.dir / "model")
                if self.repeat_left > 0:
                    self.repeat_left -= 1
                    self.lbl_stage.config(text=self.lbl_stage.cget("text") + " — 3초 뒤 다음 반복 학습 시작")
                    self.root.after(3000, self.start)
            else:
                self.repeat_left = 0
                self._load_base_choices(self.base_sel)
            self.dirty = True
            self._update_result_text()

    def _update_result_text(self):
        res = self.res
        lines = ["[ 결과 ]"]
        if self.epochs:
            e = self.epochs[-1]
            best = max(self.epochs, key=lambda r: r["val_acc"])
            lines.append(f"신경망  epoch {e['epoch']}/{e['epochs']}  학습 {e['train_acc']:.1%}  검증 {e['val_acc']:.1%}")
            lines.append(f"     최고 검증 정확도 {best['val_acc']:.1%} (epoch {best['epoch']})")
        else:
            lines.append("신경망  —")
        if self.svm_rows:
            s = "  ".join(f"C={r['C']:g}:{r['acc']:.1%}" for r in self.svm_rows)
            lines.append(f"SVM  {s}")
        if "svm_done" in res:
            lines.append(f"     → C={res['svm_done']['C']:g} 선택, 정확도 {res['svm_done']['acc']:.1%}")
        if "kmeans" in res:
            k = res["kmeans"]
            lines.append(f"K-means  {k['n_iter']}번 반복, 군집 순도 {k['purity']:.1%}")
        for m in ("3x3", "4x4"):
            if m in self.thr:
                t = self.thr[m]
                lines.append(f"CAPTCHA {m}  임계값 {t['thr']:.2f}  통과율 {t['acc']:.1%}")
        if "done" in res:
            lines.append(f"총 소요 시간 {res['done']['minutes']:.1f}분")
        self.lbl_result.config(text="\n".join(lines))

    # ---------------- 그래프 ----------------
    def redraw(self):
        if self.dirty:
            self.dirty = False
            ep = self.epochs
            bl = self.batch_loss
            if len(bl) > 600:  # 점이 너무 많으면 이동 평균으로 줄여서 그림
                k = len(bl) // 600 + 1
                bl = [(bl[i][0], sum(p[1] for p in bl[i:i + k]) / len(bl[i:i + k])) for i in range(0, len(bl), k)]
            xmax = max(self.epoch_total, 1)
            charts.draw_chart(self.cv_loss, [
                {"points": bl, "color": C_BATCH, "width": 1, "label": "배치별 손실", "dots": False},
                {"points": [(r["epoch"], r["loss"]) for r in ep], "color": C_TRAIN, "width": 3,
                 "label": "epoch 평균 손실"},
            ], title="손실 (교차 엔트로피) — 낮을수록 좋음", xlabel="epoch", xlim=(0, xmax))
            charts.draw_chart(self.cv_acc, [
                {"points": [(r["epoch"], r["train_acc"]) for r in ep], "color": C_TRAIN, "width": 3,
                 "label": "학습 정확도"},
                {"points": [(r["epoch"], r["val_acc"]) for r in ep], "color": C_VAL, "width": 3,
                 "label": "검증 정확도 (처음 보는 사진)"},
            ], title="신경망 분류 정확도 — 높을수록 좋음", xlabel="epoch", xlim=(0, xmax), ylim=(0, 1),
                percent=True, empty_text="epoch 1이 끝나면 그래프가 그려집니다")
            ser = []
            for m, col in (("3x3", C_TRAIN), ("4x4", C_VAL)):
                if m in self.thr:
                    t = self.thr[m]
                    ser.append({"points": [tuple(p) for p in t["curve"]], "color": col, "width": 2,
                                "label": f"{m}", "marker": (t["thr"], t["acc"])})
            charts.draw_chart(self.cv_thr, ser, title="임계값별 CAPTCHA 통과율 (○ = 선택값)", xlabel="임계값",
                              ylim=(0, 1), percent=True, empty_text="4단계(임계값 조정)에서 그려집니다")
        self.root.after(400, self.redraw)

    # ---------------- 기타 ----------------
    def open_viewer(self):
        import subprocess
        import sys
        subprocess.Popen([sys.executable, str(ROOT / "history_viewer.py")], cwd=str(ROOT))

    def on_close(self):
        if self.worker and self.worker.is_alive():
            if not messagebox.askyesno("종료", "학습 중입니다. 학습을 중지하고 닫을까요?\n(여기까지의 기록은 저장됩니다)"):
                return
            self.stop_flag.set()
            if self.rec:
                self.rec.log("\n■ 창을 닫아 학습을 중지했습니다.")
                self.rec.finish("stopped")
        self.root.destroy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--start", action="store_true", help="화면을 열자마자 학습 시작")
    ap.add_argument("--repeat", type=int, default=1, help="연달아 반복 학습할 횟수 (매번 직전 모델에서 이어서)")
    ap.add_argument("--lr", type=float, default=None, help="학습률 (이어서 학습할 때는 0.0005 정도 권장)")
    ap.add_argument("--scratch", action="store_true", help="첫 학습을 처음부터 새로 (기본: 앱 적용 모델에서 이어서)")
    ap.add_argument("--arch", choices=nets.ARCHS, default=None, help="모델 종류 (기본: 시작 모델과 같은 종류)")
    args = ap.parse_args()
    if args.arch and args.arch != nets.NUMPY_ARCH and not nets.torch_available():
        raise SystemExit(nets.INSTALL_HINT)
    root = tk.Tk()
    TrainApp(root, epochs=args.epochs, autostart=args.start, repeat=args.repeat, lr=args.lr, scratch=args.scratch,
             arch=args.arch)
    root.mainloop()


if __name__ == "__main__":
    main()
