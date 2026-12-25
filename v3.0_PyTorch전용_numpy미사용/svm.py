"""PyTorch 텐서로 구현한 선형 SVM (one-vs-rest, 소프트 마진).

강의 내용과의 대응
- 결정 경계:  w·x + b = 0,  w·x + b >= 0 이면 '목표 물체 있음'(+1), 아니면 없음(-1)
- 마진 2/||w|| 를 최대화  <=>  1/2 ||w||^2 최소화,  조건 y(w·x+b) >= 1
- 조건을 다 지킬 수 없는 데이터를 위해 힌지 손실 max(0, 1 - y(w·x+b)) 을 벌점으로 더한다.
      L(w,b) = 1/2 ||w||^2 + C * 평균( max(0, 1 - y(w·x+b)) )
v1.0/v2.0에서는 이 손실의 기울기를 손으로 유도했다. 여기서는 손실 식만 쓰고 기울기는 PyTorch가 자동으로 구한다.
"""
import torch


class LinearSVM:
    def __init__(self, C=1.0, epochs=400, lr=0.01):
        self.C, self.epochs, self.lr = C, epochs, lr

    def _standardize(self, X):
        return (X.double() - self.mu) / self.sd

    def fit(self, X, y, n_classes):
        X = X.double()
        self.mu, self.sd = X.mean(0), X.std(0, unbiased=False) + 1e-6
        Z = self._standardize(X)
        N, D = Z.shape
        Y = torch.full((N, n_classes), -1.0, dtype=Z.dtype, device=Z.device)
        Y[torch.arange(N, device=Z.device), y] = 1.0
        # 양성(목표 클래스)이 1/K 밖에 안 되므로 양성 샘플에 더 큰 가중치를 준다.
        npos = (Y > 0).sum(0)
        weight = torch.where(Y > 0, (N - npos) / npos, 1.0)
        weight = weight / weight.mean()

        W = torch.zeros(D, n_classes, dtype=Z.dtype, device=Z.device, requires_grad=True)
        b = torch.zeros(n_classes, dtype=Z.dtype, device=Z.device, requires_grad=True)
        opt = torch.optim.Adam([W, b], lr=self.lr)
        for t in range(1, self.epochs + 1):
            opt.param_groups[0]["lr"] = self.lr * (1 - t / (self.epochs + 1))
            hinge = (1 - Y * (Z @ W + b)).clamp(min=0)                      # max(0, 1 - y(w·x+b))
            loss = 0.5 * (W ** 2).sum() + self.C / N * (weight * hinge).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
        self.W, self.b = W.detach(), b.detach()
        return self

    def decision_function(self, X):
        """각 클래스에 대한 w·x+b 값. 양수면 그 클래스 쪽(직선 위), 음수면 반대쪽."""
        return self._standardize(X) @ self.W + self.b

    def predict(self, X):
        return self.decision_function(X).argmax(1)

    def margin(self):
        return 2.0 / self.W.norm(dim=0)

    def save(self, path):
        torch.save({"W": self.W.cpu(), "b": self.b.cpu(), "mu": self.mu.cpu(), "sd": self.sd.cpu(),
                    "C": self.C}, path)

    @classmethod
    def load(cls, path, device="cpu"):
        f = torch.load(path, map_location=device, weights_only=True)
        m = cls(C=f["C"])
        m.W, m.b, m.mu, m.sd = f["W"], f["b"], f["mu"], f["sd"]
        return m
