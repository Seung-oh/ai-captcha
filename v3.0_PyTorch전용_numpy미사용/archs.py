"""모델 종류 목록. 화면 코드가 PyTorch를 불러오지 않고도 이름을 쓸 수 있도록 따로 둔다."""
ARCH_LABEL = {"cnn": "CNN", "deep-cnn": "깊은 CNN", "rnn": "CNN+RNN", "gru": "CNN+GRU", "lstm": "CNN+LSTM"}
ARCHS = tuple(ARCH_LABEL)
RNN_ARCHS = ("rnn", "gru", "lstm")
DEFAULT_ARCH = "gru"
MODEL_FILES = ("net.pt", "svm.pt", "meta.json")
