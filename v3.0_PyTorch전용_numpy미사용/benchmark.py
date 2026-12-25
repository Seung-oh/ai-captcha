"""모델별 학습 시간 측정: 몇 epoch만 돌려 epoch당 시간을 재고 20/60 epoch 시간을 예상한다.

    py benchmark.py                       # 모든 모델 (GPU가 있으면 GPU)
    py benchmark.py --arch gru --cpu      # GRU 모델을 CPU로
첫 epoch에는 준비 시간이 섞이므로 따로 표시하고, 예상 시간은 나머지 epoch의 중앙값으로 계산한다.
"""
import argparse
import statistics

from archs import ARCH_LABEL, ARCHS
from data import load_dataset
from nets import TorchNet


def measure(arch, epochs, device=None):
    ds = load_dataset()
    net, secs = TorchNet(arch, len(ds["class_ko"]), device=device), []
    net.fit(ds["X_train"], ds["y_train"], ds["X_val"], ds["y_val"], epochs=epochs, backgrounds=ds["backgrounds"],
            log=lambda s: None, on_epoch=lambda r: secs.append(r["seconds"]))
    return net.device_name(), sum(p.numel() for p in net.net.parameters()), secs[0], statistics.median(secs[1:])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", choices=ARCHS, default=ARCHS)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--cpu", action="store_true", help="CPU로 측정")
    a = ap.parse_args()
    print(f"{'모델':<12}{'파라미터':>10}  {'첫 epoch':>8} {'이후 epoch':>9} {'20 epoch 예상':>12} {'60 epoch 예상':>12}  장치")
    for arch in a.arch:
        where, n_par, first, sec = measure(arch, max(a.epochs, 2), "cpu" if a.cpu else None)
        t = [first + sec * (n - 1) for n in (20, 60)]
        print(f"{ARCH_LABEL[arch]:<12}{n_par:>10,}  {first:>7.2f}s {sec:>8.2f}s {t[0]:>11.1f}s {t[1]:>11.1f}s  {where}",
              flush=True)
