"""넘파이로 구현한 K-means (강의 K-means 단계 1~6과 같은 순서).

단계 1: 중심 k개를 고른다
단계 2: 각 점과 중심 사이의 거리를 계산한다  (두 점 사이의 거리 = sqrt(sum((p2-p1)**2)))
단계 3: 가장 가까운 중심으로 그룹을 나누고, 그룹의 평균으로 중심을 다시 계산한다
단계 4~5: 새 중심으로 2~3을 반복한다
단계 6: 중심에 변화가 없으면 종료한다
"""
import numpy as np


class KMeans:
    def __init__(self, k, max_iter=100, seed=0, init=None):
        self.k, self.max_iter, self.seed, self.init = k, max_iter, seed, init

    @staticmethod
    def distances(X, centers):
        return np.sqrt(((X[:, None, :] - centers[None, :, :]) ** 2).sum(-1))

    def _init_centers(self, X):
        if self.init is not None:
            return np.asarray(self.init, dtype=np.float64).copy()
        # k-means++: 서로 멀리 떨어진 점을 초기 중심으로 고른다
        rng = np.random.default_rng(self.seed)
        centers = [X[rng.integers(len(X))]]
        for _ in range(1, self.k):
            d = self.distances(X, np.array(centers)).min(1) ** 2
            centers.append(X[rng.choice(len(X), p=d / d.sum())] if d.sum() > 0 else X[rng.integers(len(X))])
        return np.array(centers, dtype=np.float64)

    def fit(self, X):
        X = np.asarray(X, dtype=np.float64)
        centers = self._init_centers(X)                              # 단계 1
        for it in range(self.max_iter):
            labels = self.distances(X, centers).argmin(1)            # 단계 2, 3-1)
            new = np.array([X[labels == j].mean(0) if np.any(labels == j) else centers[j]
                            for j in range(self.k)])                 # 단계 3-2) 평균
            if np.allclose(new, centers):                            # 단계 6
                break
            centers = new
        self.centers, self.labels, self.n_iter = centers, self.distances(X, centers).argmin(1), it + 1
        return self

    def predict(self, X):
        return self.distances(np.asarray(X, dtype=np.float64), self.centers).argmin(1)


def split_high_low(scores, min_score):
    """점수 1차원 데이터를 K-means(k=2)로 '높은 그룹/낮은 그룹'으로 나눈다.
    높은 그룹이면서 min_score 이상인 타일 번호를 돌려준다 (없으면 빈 리스트 = 건너뛰기)."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.max() < min_score:
        return []
    if scores.max() - scores.min() < 0.1:  # 모두 비슷하면 나눌 필요가 없다
        return [int(i) for i in np.where(scores >= min_score)[0]]
    km = KMeans(2, init=[[scores.min()], [scores.max()]]).fit(scores[:, None])
    high = int(km.centers[:, 0].argmax())
    return [int(i) for i in np.where((km.labels == high) & (scores >= min_score))[0]]
