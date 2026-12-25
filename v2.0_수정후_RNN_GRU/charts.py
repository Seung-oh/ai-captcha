"""tkinter Canvas에 꺾은선 그래프를 그리는 작은 도구 (train_gui.py, history_viewer.py 공용).

matplotlib 없이 동작하도록 직접 그린다.
"""
import math

BG = "#1e1e1e"
PANEL = "#2b2b2b"
GRID = "#3a3a3a"
AXIS = "#888888"
TEXT = "#dddddd"
FONT = "맑은 고딕"

# 계열 색 (어두운 배경에서 잘 보이는 색)
C_TRAIN = "#4fc3f7"   # 파랑: 학습(train)
C_VAL = "#ffb74d"     # 주황: 검증(val)
C_BATCH = "#5c6b7a"   # 회색: 배치별 손실
C_GOOD = "#69f0ae"
C_BAD = "#ff8a80"
PALETTE = ["#4fc3f7", "#ffb74d", "#69f0ae", "#f48fb1", "#b39ddb", "#fff176", "#80cbc4", "#ff8a65"]


def _nice_ticks(lo, hi, n=5):
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((s * mag for s in (1, 2, 2.5, 5, 10) if s * mag >= raw), default=raw)
    start = math.floor(lo / step) * step
    ticks, v = [], start
    while v <= hi + step * 1e-6:
        if v >= lo - step * 1e-6:
            ticks.append(round(v, 10))
        v += step
    return ticks


def draw_chart(canvas, series, title="", xlabel="", ylim=None, xlim=None, percent=False,
               legend=True, empty_text="아직 데이터가 없습니다"):
    """series: [{"points": [(x, y), ...], "color": str, "width": int, "label": str, "dots": bool}]"""
    c = canvas
    c.delete("all")
    W = int(c.winfo_width()) if c.winfo_width() > 10 else int(c["width"])
    H = int(c.winfo_height()) if c.winfo_height() > 10 else int(c["height"])
    c.create_rectangle(0, 0, W, H, fill=BG, outline="")
    L, R, T, B = 52, 14, 30, 34
    c.create_text(10, 14, text=title, fill=TEXT, anchor="w", font=(FONT, 10, "bold"))

    pts_all = [p for s in series for p in s["points"]]
    if not pts_all:
        c.create_text(W / 2, H / 2, text=empty_text, fill=AXIS, font=(FONT, 9))
        return
    xs = [p[0] for p in pts_all]
    ys = [p[1] for p in pts_all]
    x0, x1 = xlim if xlim else (min(xs), max(xs))
    if x1 <= x0:
        x1 = x0 + 1
    if ylim:
        y0, y1 = ylim
    else:
        y0, y1 = min(ys), max(ys)
        pad = (y1 - y0) * 0.08 or 0.1
        y0, y1 = y0 - pad, y1 + pad
        if min(ys) >= 0 and y0 < 0:
            y0 = 0

    def X(v):
        return L + (v - x0) / (x1 - x0) * (W - L - R)

    def Y(v):
        return T + (1 - (v - y0) / (y1 - y0)) * (H - T - B)

    for t in _nice_ticks(y0, y1):
        y = Y(t)
        c.create_line(L, y, W - R, y, fill=GRID)
        lab = f"{t:.0%}" if percent else (f"{t:g}" if abs(t) >= 0.01 or t == 0 else f"{t:.0e}")
        c.create_text(L - 6, y, text=lab, fill=AXIS, anchor="e", font=(FONT, 8))
    for t in _nice_ticks(x0, x1, 6):
        x = X(t)
        c.create_line(x, H - B, x, H - B + 4, fill=AXIS)
        c.create_text(x, H - B + 6, text=f"{t:g}", fill=AXIS, anchor="n", font=(FONT, 8))
    c.create_line(L, H - B, W - R, H - B, fill=AXIS)
    c.create_line(L, T, L, H - B, fill=AXIS)
    if xlabel:
        c.create_text(W - R, H - 4, text=xlabel, fill=AXIS, anchor="se", font=(FONT, 8))

    for s in series:
        pts = [(X(x), Y(y)) for x, y in s["points"]]
        if len(pts) >= 2:
            c.create_line(*[v for p in pts for v in p], fill=s["color"], width=s.get("width", 2),
                          smooth=False)
        if s.get("dots", len(pts) <= 40):
            for px, py in pts:
                c.create_oval(px - 3, py - 3, px + 3, py + 3, fill=s["color"], outline="")
        if s.get("marker"):
            mx, my = s["marker"]
            c.create_oval(X(mx) - 6, Y(my) - 6, X(mx) + 6, Y(my) + 6, outline="white", width=2)

    if legend:
        lx = W - R
        for s in reversed([s for s in series if s.get("label")]):
            tid = c.create_text(lx, 14, text=s["label"], fill=TEXT, anchor="e", font=(FONT, 9))
            bx = c.bbox(tid)[0]
            c.create_line(bx - 20, 14, bx - 5, 14, fill=s["color"], width=3)
            lx = bx - 30
