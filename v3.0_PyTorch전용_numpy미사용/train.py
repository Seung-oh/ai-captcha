"""AI 학습 스크립트 (모든 계산을 PyTorch로, 넘파이 없이).

    py train.py                  # CIFAR-100 (자동 다운로드)로 학습
    py train.py --epochs 30      # 더 오래 학습 (정확도↑, 시간↑)
    py train.py --arch lstm      # 모델 종류: cnn deep-cnn rnn gru lstm (nets.py 참고)
    py train.py --data custom --custom-dir dataset   # 직접 모은 사진으로 학습

    py train_gui.py              # 학습 과정을 화면(그래프)으로 보면서 학습 + 기록 저장

순서: CNN 학습 -> CNN 특징으로 SVM 학습 -> K-means 군집 확인 -> CAPTCHA 임계값 조정 -> models/ 저장
"""
import argparse
import datetime as dt
import json
import time
from pathlib import Path

import torch

import runs_info
from archs import ARCH_LABEL, ARCHS, DEFAULT_ARCH
from captcha import CaptchaGenerator
from data import load_dataset
from kmeans import KMeans
from nets import TorchNet
from solver import MODEL_DIR, CaptchaSolver
from svm import LinearSVM


class StopTraining(Exception):
    """학습 화면에서 [중지]를 누르면 event 콜백이 이 예외를 던져 학습을 멈춘다."""


def _no_event(kind, **kw):
    pass


def tune_threshold(solver, gen, mode, n, log):
    chs = [gen.new(mode) for _ in range(n)]
    ans = solver.analyze_many(chs)  # 모든 문제를 한꺼번에 GPU로 계산
    best_thr, best_acc = 0.5, -1.0
    curve = []
    for k in range(4, 18):
        thr = k * 5 / 100  # 0.20 ~ 0.85
        acc = sum(c.check(solver.decide(c, a, thr).selected) for c, a in zip(chs, ans)) / n
        curve.append((thr, acc))
        if acc > best_acc:
            best_thr, best_acc = thr, acc
    log(f"  [{mode}] 최적 임계값 {best_thr:.2f}  → 검증 CAPTCHA {n}개 통과율 {best_acc:.1%}")
    return best_thr, best_acc, curve


def run_training(data="cifar100", custom_dir=None, epochs=20, batch=64, lr=1e-3,
                 log=print, event=_no_event, save_dirs=(MODEL_DIR,), init_model_dir=None, run_id=None,
                 arch=None):
    """학습 전체 과정. event(kind, **값)으로 진행 상황을 알린다 (train_gui.py가 그래프/기록에 사용).

    init_model_dir 를 주면 그 모델의 CNN 가중치에서 이어서 학습한다 (반복 학습).
    arch 는 모델 종류(archs.ARCHS). 생략하면 이어서 학습은 시작 모델과 같은 종류, 새 학습은 기본값을 쓴다.
    저장되는 meta.json 에 누적 학습 횟수(train_count)와 누적 epoch(total_epochs)를 기록한다.
    """
    t_start = time.time()
    stage_sec = {}

    def lap(name):
        stage_sec[name] = round(time.time() - t_start - sum(stage_sec.values()), 2)

    if init_model_dir:
        base_arch = runs_info.model_arch(init_model_dir)
        if arch and arch != base_arch:
            raise ValueError(f"시작 모델은 {base_arch} 인데 {arch} 로 이어서 학습할 수 없습니다. 처음부터 새로 학습하세요.")
        arch = base_arch
    arch = arch or DEFAULT_ARCH
    label = ARCH_LABEL[arch]
    if init_model_dir:
        base_count, base_epochs, base_id = runs_info.lineage(init_model_dir)
    else:
        base_count, base_epochs, base_id = 0, 0, None

    event("stage", step=0, name="데이터 불러오기")
    ds = load_dataset(data, custom_dir)
    names = [str(n) for n in ds["class_ko"]]
    K = len(names)
    log(f"클래스 {K}개: {', '.join(names)}")
    log(f"학습 {len(ds['X_train'])}장 / 검증 {len(ds['X_val'])}장 / 문제용 {len(ds['X_pool'])}장\n")
    event("dataset", classes=names, n_train=len(ds["X_train"]), n_val=len(ds["X_val"]),
          n_pool=len(ds["X_pool"]))

    lap("data")

    # 1) CNN / CNN+RNN
    event("stage", step=1, name=f"{label} 학습")
    log(f"1) {label} 학습 (순방향/역전파 + 경사하강법)")
    if init_model_dir:
        cnn = TorchNet.load(Path(init_model_dir) / "net.pt")
        if cnn.n_classes != K:
            raise ValueError(f"이어서 학습할 모델의 클래스 수({cnn.n_classes})가 데이터({K})와 다릅니다.")
        log(f"  이어서 학습: {init_model_dir}  ({runs_info.count_label(base_count, base_epochs)} 모델에서 시작)")
    else:
        cnn = TorchNet(arch, K, seed=0)
        log("  처음부터 새로 학습 (무작위 가중치에서 시작)")
    log(f"  → 끝나면 {runs_info.count_label(base_count + 1, base_epochs + epochs)} 모델이 됩니다")
    log(f"  계산 장치: {cnn.device_name()}")
    y_tr, y_va = ds["y_train"].to(cnn.device), ds["y_val"].to(cnn.device)
    cnn = cnn.fit(
        ds["X_train"], ds["y_train"], ds["X_val"], ds["y_val"],
        epochs=epochs, batch_size=batch, lr=lr,
        log=log, backgrounds=ds["backgrounds"], seed=1 + base_epochs,
        on_batch=lambda ep, b, nb, loss: event("batch", epoch=ep, batch=b, n_batches=nb, loss=loss),
        on_epoch=lambda rec: event("epoch", **rec))
    f_tr, p_tr = cnn.features_and_proba(ds["X_train"])
    f_va, p_va = cnn.features_and_proba(ds["X_val"])
    cnn_acc = (p_va.argmax(1) == y_va).float().mean().item()
    log(f"  {label} 검증 정확도: {cnn_acc:.1%}\n")
    lap("net")
    event("cnn_done", val_acc=cnn_acc)

    # 2) SVM (C 값은 검증 정확도로 선택)
    event("stage", step=2, name="SVM 학습")
    log("2) SVM 학습 (CNN 특징 256개 → 클래스별 w·x+b)")
    best = None
    for C in (0.1, 1.0, 10.0):
        svm = LinearSVM(C=C).fit(f_tr, y_tr, K)
        acc = (svm.predict(f_va) == y_va).float().mean().item()
        margin = svm.margin().mean().item()
        log(f"  C={C:<5}  검증 정확도 {acc:.1%}  평균 마진 2/||w|| = {margin:.3f}")
        event("svm", C=C, acc=acc, margin=margin)
        if best is None or acc > best[1]:
            best = (svm, acc, C)
    svm, svm_acc, best_C = best
    log(f"  → C={best_C} 선택\n")
    event("svm_done", C=best_C, acc=svm_acc)
    lap("svm")

    # 3) K-means: 라벨 없이 CNN 특징만으로 사진이 클래스별로 묶이는지 확인
    event("stage", step=3, name="K-means 군집화")
    log("3) K-means 군집화 (라벨 없이 특징만으로 묶기)")
    z = (f_va.double() - svm.mu) / svm.sd
    km = KMeans(K, seed=0).fit(z)
    table = torch.bincount(km.labels * K + y_va, minlength=K * K).reshape(K, K)  # 군집 × 실제 클래스 장수
    purity = table.amax(1).sum().item() / len(z)
    log(f"  {km.n_iter}번 반복 후 수렴, 군집 순도(purity) {purity:.1%}")
    log("  (CAPTCHA를 풀 때는 K-means(k=2)로 타일 점수를 '고를 것/버릴 것'으로 나눔)\n")
    event("kmeans", n_iter=int(km.n_iter), purity=purity)
    lap("kmeans")

    # 4) CAPTCHA 판정 임계값 조정 (검증용 사진으로 만든 문제 사용)
    log("4) CAPTCHA 임계값 조정")
    solver = CaptchaSolver(cnn, svm, names)
    gen = CaptchaGenerator(ds["X_val"], ds["y_val"], ds["backgrounds"], names, seed=123)
    event("stage", step=4, name="임계값 조정 (3×3 문제 400개)")
    thr3, acc3, curve3 = tune_threshold(solver, gen, "3x3", 400, log)
    event("threshold", mode="3x3", thr=thr3, acc=acc3, curve=curve3)
    event("stage", step=4, name="임계값 조정 (4×4 문제 400개)")
    thr4, acc4, curve4 = tune_threshold(solver, gen, "4x4", 400, log)
    event("threshold", mode="4x4", thr=thr4, acc=acc4, curve=curve4)
    lap("threshold")

    # 5) 저장
    event("stage", step=5, name="모델 저장")
    meta = {
        "arch": arch, "stage_seconds": stage_sec,
        "class_names": names, "data": data, "custom_dir": custom_dir,
        "threshold_3x3": thr3, "threshold_4x4": thr4,
        "cnn_val_acc": cnn_acc, "svm_val_acc": svm_acc, "svm_C": best_C,
        "kmeans_purity": purity, "val_pass_3x3": acc3, "val_pass_4x4": acc4,
        "epochs": epochs,
        "train_count": base_count + 1, "total_epochs": base_epochs + epochs,
        "base_model": base_id, "run_id": run_id,
    }
    for d in save_dirs:
        d.mkdir(parents=True, exist_ok=True)
        cnn.save(d / "net.pt")
        svm.save(d / "svm.pt")
        (d / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    minutes = (time.time() - t_start) / 60
    log(f"\n모델 저장 완료: {', '.join(str(d) for d in save_dirs)}  (총 {minutes:.1f}분)")
    event("done", meta=meta, minutes=minutes)
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", choices=["cifar100", "custom"], default="cifar100")
    ap.add_argument("--custom-dir", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--arch", choices=ARCHS, default=None, help=f"모델 종류 (기본: {DEFAULT_ARCH})")
    ap.add_argument("--no-apply", action="store_true", help="앱(models/)에 적용하지 않고 runs/ 에만 저장")
    ap.add_argument("--continue-from", default=None,
                    help="이 모델 폴더에서 이어서 학습 (예: models). 생략하면 처음부터 새로 학습")
    args = ap.parse_args()

    arch = args.arch or (runs_info.model_arch(args.continue_from) if args.continue_from else DEFAULT_ARCH)
    # 터미널로 학습해도 runs/<날짜_시간>/ 에 기록과 모델을 남긴다 → 앱/학습 화면의 모델 선택 창에 자동으로 나타남
    run_id = dt.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir = runs_info.RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    base = None
    if args.continue_from:
        c, t, rid = runs_info.lineage(args.continue_from)
        base = {"id": rid, "dir": runs_info.hide_paths(args.continue_from), "count": c, "total_epochs": t}
    h = {"id": run_id, "status": "running", "started": dt.datetime.now().isoformat(timespec="seconds"),
         "finished": None, "settings": {"epochs": args.epochs, "batch": args.batch, "lr": args.lr, "data": args.data,
                                       "arch": arch, "apply_to_app": not args.no_apply, "via": "train.py"},
         "epochs": [], "batch_loss": [], "svm": [], "threshold": {}, "kmeans": None, "cnn_val_acc": None,
         "result": None, "base": base}
    hist_f = run_dir / "history.json"
    log_f = open(run_dir / "log.txt", "w", encoding="utf-8")

    def save():
        hist_f.write_text(json.dumps(h, ensure_ascii=False, indent=1), encoding="utf-8")

    def log(line=""):
        print(line)
        log_f.write(runs_info.hide_paths(line) + "\n")
        log_f.flush()

    def event(kind, **kw):
        if kind == "batch":
            h["batch_loss"].append([round(kw["epoch"] - 1 + kw["batch"] / kw["n_batches"], 4), round(kw["loss"], 4)])
            return
        if kind == "dataset":
            h["dataset"] = kw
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
            h["result"], h["minutes"] = kw["meta"], kw["minutes"]
        save()

    save()
    try:
        run_training(args.data, args.custom_dir, args.epochs, args.batch, args.lr, log=log, event=event,
                     save_dirs=[run_dir / "model"] + ([] if args.no_apply else [MODEL_DIR]),
                     init_model_dir=args.continue_from, run_id=run_id, arch=arch)
        h["status"] = "done"
    except KeyboardInterrupt:
        h["status"] = "stopped"
        raise
    except Exception:
        h["status"] = "error"
        raise
    finally:
        h["finished"] = dt.datetime.now().isoformat(timespec="seconds")
        save()
        log_f.close()
    print(f"기록 저장: {run_dir}")
    if not args.no_apply:
        print("이제 'py app.py' 로 CAPTCHA 화면을 실행하세요.")


if __name__ == "__main__":
    main()
