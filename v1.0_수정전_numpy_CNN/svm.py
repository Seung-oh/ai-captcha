"""넘파이로 구현한 선형 SVM (one-vs-rest, 소프트 마진).

강의 내용과의 대응
- 결정 경계:  w·x + b = 0,  w·x + b >= 0 이면 '목표 물체 있음'(+1), 아니면 없음(-1)
- 마진 2/||w|| 를 최대화  <=>  1/2 ||w||^2 최소화,  조건 y(w·x+b) >= 1
- 조건을 다 지킬 수 없는 데이터를 위해 힌지 손실 max(0, 1 - y(w·x+b)) 을 벌점으로 더한다.
      L(w,b) = 1/2 ||w||^2 + C * 평균( max(0, 1 - y(w·x+b)) )
  이 손실을 경사하강법으로 최소화한다.
CAPTCHA는 "이 타일에 오토바이가 있나?"라는 예/아니오 문제이므로 클래스마다 SVM을 하나씩 둔다.
"""
import numpy as np


class LinearSVM:
    def __init__(self, C=1.0, epochs=400, lr=0.01):
        self.C, self.epochs, self.lr = C, epochs, lr

    def _standardize(self, X):
        return (X - self.mu) / self.sd

    def fit(self, X, y, n_classes):
        X = X.astype(np.float64)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = self._standardize(X)
        N, D = Z.shape
        Y = -np.ones((N, n_classes))
        Y[np.arange(N), y] = 1.0
        # 양성(목표 클래스)이 1/K 밖에 안 되므로 양성 샘플에 더 큰 가중치를 준다.
        npos = (Y > 0).sum(0)
        weight = np.where(Y > 0, (N - npos) / npos, 1.0)
        weight /= weight.mean()

        self.W = np.zeros((D, n_classes))
        self.b = np.zeros(n_classes)
        mW, vW = np.zeros_like(self.W), np.zeros_like(self.W)
        mb, vb = np.zeros_like(self.b), np.zeros_like(self.b)
        b1, b2, eps = 0.9, 0.999, 1e-8
        for t in range(1, self.epochs + 1):
            S = Z @ self.W + self.b                   # w·x + b
            violate = (Y * S) < 1                     # 마진 안쪽이거나 잘못 분류된 점
            dS = -(self.C / N) * weight * Y * violate
            gW = self.W + Z.T @ dS                    # d/dw [1/2||w||^2 + C*hinge]
            gb = dS.sum(0)
            mW = b1 * mW + (1 - b1) * gW; vW = b2 * vW + (1 - b2) * gW ** 2
            mb = b1 * mb + (1 - b1) * gb; vb = b2 * vb + (1 - b2) * gb ** 2
            lr = self.lr * (1 - t / (self.epochs + 1))
            self.W -= lr * (mW / (1 - b1 ** t)) / (np.sqrt(vW / (1 - b2 ** t)) + eps)
            self.b -= lr * (mb / (1 - b1 ** t)) / (np.sqrt(vb / (1 - b2 ** t)) + eps)
        return self

    def decision_function(self, X):
        """각 클래스에 대한 w·x+b 값. 양수면 그 클래스 쪽(직선 위), 음수면 반대쪽."""
        return self._standardize(X.astype(np.float64)) @ self.W + self.b

    def predict(self, X):
        return self.decision_function(X).argmax(1)

    def margin(self):
        return 2.0 / np.linalg.norm(self.W, axis=0)

    def save(self, path):
        np.savez(path, W=self.W, b=self.b, mu=self.mu, sd=self.sd, C=np.array(self.C))

    @classmethod
    def load(cls, path):
        with np.load(path) as f:
            m = cls(C=float(f["C"]))
            m.W, m.b, m.mu, m.sd = f["W"], f["b"], f["mu"], f["sd"]
        return m
