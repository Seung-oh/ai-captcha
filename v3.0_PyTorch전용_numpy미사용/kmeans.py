"""PyTorch 텐서로 구현한 K-means (강의 K-means 단계 1~6과 같은 순서).

단계 1: 중심 k개를 고른다
단계 2: 각 점과 중심 사이의 거리를 계산한다  (torch.cdist = sqrt(sum((p2-p1)**2)))
단계 3: 가장 가까운 중심으로 그룹을 나누고, 그룹의 평균으로 중심을 다시 계산한다
단계 4~5: 새 중심으로 2~3을 반복한다
단계 6: 중심에 변화가 없으면 종료한다
"""
import torch


class KMeans:
    def __init__(self, k, max_iter=100, seed=0):
        self.k, self.max_iter, self.seed = k, max_iter, seed

    def _init_centers(self, X):
        """k-means++: 서로 멀리 떨어진 점을 초기 중심으로 고른다."""
        gen = torch.Generator(X.device).manual_seed(self.seed)
        centers = X[torch.randint(len(X), (1,), generator=gen, device=X.device)]
        while len(centers) < self.k:
            d2 = torch.cdist(X, centers).amin(1) ** 2
            if d2.sum() == 0:
                d2 = torch.ones_like(d2)
            centers = torch.cat([centers, X[torch.multinomial(d2, 1, generator=gen)]])
        return centers

    def fit(self, X):
        centers = self._init_centers(X)                                     # 단계 1
        for it in range(self.max_iter):
            labels = torch.cdist(X, centers).argmin(1)                      # 단계 2, 3-1)
            count = torch.bincount(labels, minlength=self.k)
            total = torch.zeros_like(centers).index_add_(0, labels, X)
            new = torch.where(count[:, None] > 0, total / count.clamp(min=1)[:, None], centers)  # 단계 3-2) 평균
            if torch.allclose(new, centers):                                # 단계 6
                break
            centers = new
        self.centers, self.labels, self.n_iter = centers, torch.cdist(X, centers).argmin(1), it + 1
        return self


def split_high(scores, max_iter=100):
    """여러 문제의 점수를 한꺼번에 K-means(k=2)로 나눈다.
    scores: (문제 수, 점수 수) → 높은 그룹이면 True 인 같은 모양의 표. 초기 중심은 최솟값과 최댓값."""
    lo, hi = scores.amin(1, keepdim=True), scores.amax(1, keepdim=True)
    same = hi - lo < 1e-9
    for _ in range(max_iter):
        high = (scores - hi).abs() < (scores - lo).abs()
        n = high.sum(1, keepdim=True)
        new_hi = torch.where(n > 0, (scores * high).sum(1, keepdim=True) / n.clamp(min=1), hi)
        new_lo = (scores * ~high).sum(1, keepdim=True) / (~high).sum(1, keepdim=True).clamp(min=1)
        done = torch.allclose(new_hi, hi) and torch.allclose(new_lo, lo)
        lo, hi = new_lo, new_hi
        if done:
            break
    return ((scores - hi).abs() < (scores - lo).abs()) | same
