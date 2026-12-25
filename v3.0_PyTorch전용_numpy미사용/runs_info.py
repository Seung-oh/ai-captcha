"""runs/ 학습 기록 목록 + 모델의 '누적 학습 횟수' 계산 (app.py, history_viewer.py, train_gui.py 공용).

모델은 이전 모델에 이어서 반복 학습할 수 있고, 그때마다 누적 값이 올라간다.
    누적 학습 횟수 = 이 모델이 지금까지 학습된 횟수 (이어서 학습할 때마다 +1)
    누적 epoch    = 지금까지 학습한 epoch 합계

- 0000_기존모델       → 누적 0회 · 0 epoch (기준점)
- 처음부터 새로 학습   → 누적 1회 · 이번 epoch
- 어떤 모델에서 이어서 → (그 모델의 누적 + 1)회 · (그 모델의 epoch + 이번 epoch)
"""
import json
import re
from pathlib import Path

from archs import ARCH_LABEL, MODEL_FILES

ROOT = Path(__file__).resolve().parent
RUNS_DIR = ROOT / "runs"
MODEL_DIR = ROOT / "models"
BASELINE_ID = "0000_기존모델"


def hide_paths(text):
    """기록에 남길 글에서 개인 폴더 경로를 지운다 (프로젝트 안은 상대 경로, 그 밖의 사용자 폴더는 ~)."""
    text = str(text)
    for folder, inside, itself in ((ROOT, "", "."), (Path.home(), "~/", "~")):
        # C:\a\b, C:\\a\\b, C:/a/b 를 모두 같은 경로로 본다
        pattern = r"[\\/]+".join(re.escape(p.strip("\\/")) for p in folder.parts)
        text = re.sub(pattern + r"[\\/]+", inside, text, flags=re.I)
        text = re.sub(pattern + r"(?!\w)", itself, text, flags=re.I)
    return text


def _read_meta(model_dir):
    try:
        return json.loads((Path(model_dir) / "meta.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def same_model(a, b):
    try:
        a, b = Path(a), Path(b)
        return (a / "meta.json").read_bytes() == (b / "meta.json").read_bytes() and \
            (a / "net.pt").stat().st_size == (b / "net.pt").stat().st_size
    except OSError:
        return False


def load_runs():
    """오래된 것부터 정렬된 기록 목록. 각 기록에 _dir, count(누적 학습 횟수), total_epochs(누적 epoch)를 붙인다."""
    runs = []
    if RUNS_DIR.exists():
        for d in sorted(RUNS_DIR.iterdir()):
            f = d / "history.json"
            if not f.exists():
                continue
            try:
                h = json.loads(f.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                continue
            h["_dir"] = d
            runs.append(h)
    for h in runs:
        if h.get("id") == BASELINE_ID or h.get("status") == "imported":
            h["count"], h["total_epochs"] = 0, 0
            continue
        base = h.get("base") or {"count": 0, "total_epochs": 0}
        h["count"] = base["count"] + 1
        h["total_epochs"] = base["total_epochs"] + len(h.get("epochs") or [])
    return runs


def lineage(model_dir):
    """모델 폴더의 (누적 학습 횟수, 누적 epoch, 기록 id). 모르는 모델이면 기준점(0, 0)으로 본다."""
    meta = _read_meta(model_dir)
    if "train_count" in meta:
        return meta["train_count"], meta["total_epochs"], meta.get("run_id")
    for h in load_runs():
        if same_model(model_dir, h["_dir"] / "model"):
            return h["count"], h["total_epochs"], h["id"]
    return 0, 0, None


def count_label(count, total_epochs):
    return f"누적 학습 {count}회 · {total_epochs} epoch"


def _has_model(d):
    return all((Path(d) / f).exists() for f in MODEL_FILES)


def arch_label(meta):
    return ARCH_LABEL.get(meta.get("arch"), "?")


def model_arch(model_dir):
    """모델 폴더의 모델 종류 (meta.json 의 arch)."""
    return _read_meta(model_dir).get("arch")


def model_choices():
    """[(목록에 보일 이름, 모델 폴더)] — models/ + runs/<기록>/model 중 학습이 끝난 것 (최신이 위).
    이름 예: '누적 학습 2회 · 40 epoch  (CNN 73.0%, 3×3 41%, 4×4 40%)  12-10 14:02'"""
    def scores(d):
        m = _read_meta(d)
        try:
            return f"  (CNN {m['cnn_val_acc']:.1%}, 3×3 {m['val_pass_3x3']:.0%}, 4×4 {m['val_pass_4x4']:.0%})"
        except (KeyError, TypeError, ValueError):
            return ""

    runs = [h for h in load_runs() if _has_model(h["_dir"] / "model")]
    out = []
    if _has_model(MODEL_DIR):
        c, t, _ = lineage(MODEL_DIR)
        out.append((f"현재 적용된 모델 (models/) = {count_label(c, t)}{scores(MODEL_DIR)}", MODEL_DIR))
    for h in reversed(runs):
        d = h["_dir"] / "model"
        when = "" if h["count"] == 0 else f"  {h['id'][5:10]} {h['id'][11:16].replace('-', ':')}"
        out.append((f"{run_label(h)}{scores(d)}{when}", d))
    return out


def model_entries():
    """모델 선택 창(model_picker.py)용: 저장된 모델이 있는 모든 기록. 부를 때마다 runs/ 를 새로 읽으므로
    새로 학습한 모델이 자동으로 포함된다."""
    out = []
    for h in load_runs():
        d = h["_dir"] / "model"
        if not _has_model(d):
            continue
        m = _read_meta(d)
        out.append({
            "id": h["id"], "dir": d, "count": h["count"], "total_epochs": h["total_epochs"],
            "label": f"{run_label(h)}  [{arch_label(m)}]", "arch": m.get("arch"), "cnn": m.get("cnn_val_acc"),
            "p3": m.get("val_pass_3x3"), "p4": m.get("val_pass_4x4"),
            "time": (h.get("finished") or h.get("started") or "").replace("T", " ")[:16],
            "baseline": h["id"] == BASELINE_ID or h.get("status") == "imported",
            "applied": same_model(MODEL_DIR, d),
        })
    return out


def run_label(h):
    """예: '누적 학습 0회 · 0 epoch (기존 모델)',  '누적 학습 2회 · 40 epoch'"""
    s = count_label(h["count"], h["total_epochs"])
    return s + " (기존 모델)" if h["count"] == 0 else s
