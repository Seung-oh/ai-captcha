"""모델별 학습 시간 측정: 몇 epoch만 돌려 epoch당 시간을 재고 20/60 epoch 시간을 예상한다.

    py benchmark.py                       # 모든 모델 (GPU가 있으면 GPU)
    py benchmark.py --arch gru --cpu      # GRU 모델을 CPU로
첫 epoch에는 준비 시간이 섞이므로 따로 표시하고, 예상 시간은 나머지 epoch의 중앙값으로 계산한다.
"""
import argparse

import numpy as np

import nets
from data import augment_batch, load_dataset


def measure(arch, epochs, device=None):
    ds = load_dataset()
    K = len(ds["class_ko"])
    if arch == nets.NUMPY_ARCH:
        rng = np.random.default_rng(0)
        net, extra = nets.create_net(arch, K), {"augment": lambda xb: augment_batch(xb, rng, ds["backgrounds"])}
    else:
        net, extra = nets.TorchNet(arch, K, device=device), {"backgrounds": ds["backgrounds"]}
    secs = []
    net.fit(ds["X_train"], ds["y_train"], ds["X_val"], ds["y_val"], epochs=epochs, log=lambda s: None,
            on_epoch=lambda r: secs.append(r["seconds"]), **extra)
    where = "CPU (numpy)" if arch == nets.NUMPY_ARCH else net.device_name()
    n_par = sum(v.size for l in net.layers for v in l.p.values()) if arch == nets.NUMPY_ARCH else \
        sum(p.numel() for p in net.net.parameters())
    return where, n_par, secs[0], float(np.median(secs[1:]))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", nargs="+", choices=nets.ARCHS, default=None)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--cpu", action="store_true", help="PyTorch 모델도 CPU로 측정")
    a = ap.parse_args()
    archs = a.arch or (nets.ARCHS if nets.torch_available() else (nets.NUMPY_ARCH,))
    print(f"{'모델':<16}{'파라미터':>10}  {'첫 epoch':>8} {'이후 epoch':>9} {'20 epoch 예상':>12} {'60 epoch 예상':>12}  장치")
    for arch in archs:
        where, n_par, first, sec = measure(arch, max(a.epochs, 2), "cpu" if a.cpu else None)
        t = [first + sec * (n - 1) for n in (20, 60)]
        print(f"{nets.ARCH_LABEL[arch]:<16}{n_par:>10,}  {first:>7.2f}s {sec:>8.2f}s {t[0]:>11.1f}s {t[1]:>11.1f}s  {where}",
              flush=True)
