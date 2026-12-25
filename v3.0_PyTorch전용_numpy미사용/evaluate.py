"""학습한 AI가 처음 보는 사진(문제용 세트)으로 만든 CAPTCHA를 얼마나 통과하는지 측정한다.

    py evaluate.py            # 3x3 / 4x4 각각 1000문제
    py evaluate.py -n 5000 --model runs/<기록>/model
"""
import argparse
import json
from pathlib import Path

from captcha import CaptchaGenerator
from data import load_dataset
from solver import MODEL_DIR, CaptchaSolver


def score(solver, chs):
    """문제 목록을 풀고 (통과 수, 타일 정밀도, 재현율, 건너뛰기 정답 수, 건너뛰기 문제 수)를 돌려준다."""
    ok = tp = fp = fn = skip_ok = skip_n = 0
    for ch, an in zip(chs, solver.analyze_many(chs)):
        sel = set(solver.decide(ch, an).selected)
        ok += ch.check(sel)
        if not ch.answer:
            skip_n += 1
            skip_ok += not sel
        tp += len(sel & ch.allowed)
        fp += len(sel - ch.allowed)
        fn += len(ch.answer - sel)
    return ok, tp / max(tp + fp, 1), 1 - fn / max(fn + tp, 1), skip_ok, skip_n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-n", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--model", default=None, help="모델 폴더 (예: runs/<기록>/model). 생략하면 models/")
    args = ap.parse_args()
    model_dir = Path(args.model) if args.model else MODEL_DIR
    if not CaptchaSolver.available(model_dir):
        raise SystemExit(f"{model_dir} 폴더에 모델이 없습니다. 먼저 'py train.py' 를 실행하세요.")
    meta = json.loads((model_dir / "meta.json").read_text(encoding="utf-8"))
    ds = load_dataset(meta["data"], meta.get("custom_dir"))
    solver = CaptchaSolver.load(model_dir)

    feats, probs = solver.net.features_and_proba(ds["X_pool"])
    y = ds["y_pool"].to(solver.net.device)
    print(f"문제용 사진 {len(y)}장 분류 정확도:  신경망 {(probs.argmax(1) == y).float().mean().item():.1%}   "
          f"신경망 특징+SVM {(solver.svm.predict(feats) == y).float().mean().item():.1%}")

    gen = CaptchaGenerator(ds["X_pool"], ds["y_pool"], ds["backgrounds"], solver.class_names, seed=args.seed)
    for mode in ("3x3", "4x4"):
        ok, prec, rec, skip_ok, skip_n = score(solver, [gen.new(mode) for _ in range(args.n)])
        print(f"[{mode}] CAPTCHA 통과율 {ok / args.n:.1%}  ({ok}/{args.n})   "
              f"타일 정밀도 {prec:.1%}  재현율 {rec:.1%}   '건너뛰기' 문제 정답률 {skip_ok}/{skip_n}")


if __name__ == "__main__":
    main()
