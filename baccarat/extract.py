"""결과 표(비드 플레이트) 이미지 -> P/B/T 시퀀스 추출.

화면 캡처(권장) 또는 사진에서 파랑(P)/빨강(B)/초록(T) 원을 색으로 찾아,
격자(6행, 위->아래, 왼->오른쪽 열 순서)로 정렬해 판 순서대로 읽는다.
"""
from __future__ import annotations

import csv
import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROWS = 6


@dataclass
class Cell:
    symbol: str  # 'P' | 'B' | 'T'
    col: int
    row: int
    cx: float
    cy: float
    faded: bool = False  # 흐린 칸(진행 중/방금 추가) 가능성


@dataclass
class Extraction:
    path: str
    cells: list[Cell] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def sequence(self) -> str:
        return "".join(c.symbol for c in self.cells)


def _color_masks(img: np.ndarray) -> dict[str, np.ndarray]:
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    sat = (s > 90) & (v > 80)
    masks = {
        "B": sat & ((h <= 8) | (h >= 170)),  # 빨강
        "P": sat & (h >= 100) & (h <= 128),  # 파랑
        "T": sat & (h >= 40) & (h <= 85),  # 초록
    }
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return {
        sym: cv2.morphologyEx(m.astype(np.uint8) * 255, cv2.MORPH_CLOSE, k)
        for sym, m in masks.items()
    }


def _blobs(mask: np.ndarray, min_area: float) -> list[tuple[float, float, float]]:
    n, _, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for i in range(1, n):
        area = stats[i, cv2.CC_STAT_AREA]
        if area >= min_area:
            out.append((cents[i][0], cents[i][1], float(area)))
    return out


def extract_image(img: np.ndarray, path: str = "") -> Extraction:
    res = _extract_blobs(img, path)
    if getattr(res, "_merged", False) or any("행 수" in w or "일치" in w for w in res.warnings):
        alt = extract_lattice(img, path)
        n = len(alt.cells)
        if n and (n >= len(res.cells)):
            return alt
    return res


def _extract_blobs(img: np.ndarray, path: str = "") -> Extraction:
    res = Extraction(path=path)
    masks = _color_masks(img)
    h, w = img.shape[:2]

    # 원 크기 추정: 가장 큰 색 덩어리들의 중앙값
    all_blobs: list[tuple[str, float, float, float]] = []
    for sym, m in masks.items():
        for x, y, a in _blobs(m, min_area=(h * w) * 0.0004):
            all_blobs.append((sym, x, y, a))
    if not all_blobs:
        res.warnings.append("원을 찾지 못했습니다(표 영역이 맞는지 확인).")
        return res

    areas = np.array([a for _, _, _, a in all_blobs])
    med = float(np.median(areas))
    # 가장자리에 잘린 원, 페어 점(작은 덩어리) 제거
    res._merged = bool(sum(1 for b in all_blobs if b[3] > 1.7 * med) >= 1)  # type: ignore[attr-defined]
    all_blobs = [b for b in all_blobs if 0.6 * med <= b[3] <= 2.0 * med]
    if not all_blobs:
        res.warnings.append("원을 찾지 못했습니다(표 영역이 맞는지 확인).")
        return res
    diam = float(np.sqrt(med / np.pi) * 2)

    # 행: y를 정렬해 간격이 큰 곳에서 끊어 ROWS개 행으로 묶는다(기울어진 사진에도 견딤)
    items = sorted(all_blobs, key=lambda b: b[2])
    rows_: list[list[tuple[str, float, float, float]]] = [[items[0]]]
    for b in items[1:]:
        if b[2] - rows_[-1][-1][2] > diam * 0.6:
            rows_.append([b])
        else:
            rows_[-1].append(b)
    if len(rows_) != ROWS:
        res.warnings.append(f"행 수 {len(rows_)} (기대 {ROWS}): 표 영역/기울기 확인.")
    # 행 안에서는 x 순서가 곧 열 순서(열은 위에서 아래로 채워지므로 중간 빈칸 없음)
    for r, row in enumerate(rows_):
        for c, (sym, x, y, a) in enumerate(sorted(row, key=lambda b: b[1])):
            res.cells.append(Cell(sym, c, r, x, y))

    # 흐림 판정(채도)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sats = []
    r = max(2, int(np.sqrt(med) * 0.25))
    for c in res.cells:
        x0, y0 = int(c.cx), int(c.cy)
        patch = hsv[max(0, y0 - r) : y0 + r + 1, max(0, x0 - r) : x0 + r + 1, 1]
        sats.append(float(patch.mean()) if patch.size else 0.0)
    sats = np.array(sats)
    if len(sats) >= 3:
        cut = np.median(sats) * 0.6
        for c, s in zip(res.cells, sats):
            c.faded = s < cut

    res.cells.sort(key=lambda c: (c.col, c.row))
    # 일관성: 행별 개수는 앞쪽 행이 L, 뒤쪽 행이 L-1 형태여야 한다.
    lens = [sum(1 for c in res.cells if c.row == r) for r in range(len(rows_))]
    if lens and (max(lens) - min(lens) > 1 or lens != sorted(lens, reverse=True)):
        res.warnings.append(f"행별 칸 수 불일치 {lens}: 누락/오인식 의심.")
    n = len(res.cells)
    if not (60 <= n <= 67):
        res.warnings.append(f"판 수 {n}: 60~67 범위 밖(진행 중 캡처이거나 인식 오류).")
    if any(c.faded for c in res.cells):
        res.warnings.append("흐린 칸 포함(마지막 판이 진행 중일 수 있음).")
    return res


def _dominant_area(areas: np.ndarray) -> float:
    """원 한 개의 면적 추정: 면적 가중 최빈값(작은 노이즈 조각이 많아도, 붙은 덩어리가 섞여도 견딤)."""
    best, best_w = float(np.median(areas)), -1.0
    for a in areas:
        members = areas[(areas >= 0.75 * a) & (areas <= 1.33 * a)]
        w = float(members.sum())
        if w > best_w:
            best_w, best = w, float(np.median(members))
    return best


def _centers(vals: list[float], gap: float) -> list[float]:
    vals = sorted(vals)
    groups = [[vals[0]]]
    for v in vals[1:]:
        if v - groups[-1][-1] > gap:
            groups.append([v])
        else:
            groups[-1].append(v)
    return [float(np.mean(g)) for g in groups]


def _lattice_axis(centers: list[float]) -> tuple[float, float]:
    """클러스터 중심들로 (원점, 간격) 추정. 중간에 빠진 칸이 있어도 정수배로 보정."""
    if len(centers) < 2:
        return (centers[0], 0.0)
    diffs = np.diff(centers)
    base = float(np.min(diffs))
    pitch = float(np.mean([d / max(1, round(d / base)) for d in diffs]))
    return (centers[0], pitch)


def extract_lattice(img: np.ndarray, path: str = "") -> Extraction:
    """붙어 있는 원/연한 원에도 견디는 방식: 칸 격자를 먼저 추정하고 칸마다 색을 판정한다."""
    res = Extraction(path=path)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    sat = (s > 60) & (v > 60)
    hue_masks = {
        "B": sat & ((h <= 10) | (h >= 165)),
        "P": sat & (h >= 95) & (h <= 125),
        "T": sat & (h >= 55) & (h <= 90),
    }
    any_color = np.zeros(h.shape, np.uint8)
    for m in hue_masks.values():
        any_color |= m.astype(np.uint8)
    any_color = cv2.morphologyEx(any_color * 255, cv2.MORPH_CLOSE,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    n, lab, st, ce = cv2.connectedComponentsWithStats(any_color, 8)
    blobs = [(ce[i][0], ce[i][1], st[i, 4]) for i in range(1, n) if st[i, 4] >= 0.0003 * h.size / 6]
    if len(blobs) < 3:
        res.warnings.append("원을 찾지 못했습니다(표 영역이 맞는지 확인).")
        return res
    areas = np.array([b[2] for b in blobs], dtype=float)
    single = _dominant_area(areas)
    clean = [b for b in blobs if 0.6 * single <= b[2] <= 1.6 * single]
    if len(clean) < 3:
        clean = blobs
    diam = float(np.sqrt(single / np.pi) * 2)
    xs = _centers([b[0] for b in clean], diam * 0.6)
    ys = _centers([b[1] for b in clean], diam * 0.6)
    x0, px = _lattice_axis(xs)
    y0, py = _lattice_axis(ys)
    # 세트 초반에는 열/행이 하나뿐이라 간격을 못 구할 수 있다: 칸은 정사각 격자이므로 서로 보완
    if px <= 0 and py > 0:
        px = py
    elif py <= 0 and px > 0:
        py = px
    elif px <= 0 and py <= 0:
        px = py = diam * 1.2
    if px <= 0 or py <= 0:
        res.warnings.append("격자 간격을 추정하지 못했습니다.")
        return res
    # 첫 열/첫 행이 잘려 있을 수 있으므로 원점을 왼/위쪽으로 확장
    c_min = -int(max(0, np.floor((x0 - 0.2 * px) / px)))
    r_min = -int(max(0, np.floor((y0 - 0.2 * py) / py)))
    H, W = h.shape
    ncols = int(np.ceil((W - x0) / px)) + 1
    min_cnt = 0.25 * single
    r_lo = -1 if (y0 - 0.2 * py) / py >= 1 else 0
    cells = []
    for c in range(c_min, ncols):
        for r in range(r_min, r_min + ROWS if r_min < 0 else ROWS):
            cx, cy = x0 + c * px, y0 + r * py
            xa, xb = int(max(0, cx - 0.5 * px)), int(min(W, cx + 0.5 * px))
            ya, yb = int(max(0, cy - 0.5 * py)), int(min(H, cy + 0.5 * py))
            if xb <= xa or yb <= ya:
                continue
            counts = {sym: int(m[ya:yb, xa:xb].sum()) for sym, m in hue_masks.items()}
            sym = max(counts, key=counts.get)
            if counts[sym] >= min_cnt:
                cells.append(Cell(sym, c - c_min, r - r_min, cx, cy))
    cells.sort(key=lambda c: (c.col, c.row))
    kept, dropped = _contiguous(cells)
    if dropped:
        res.warnings.append(f"빈 칸 뒤의 {dropped}칸은 노이즈로 보고 제외")
    res.cells = kept
    res.warnings.append("격자(lattice) 모드로 인식")
    return res


def _contiguous(cells: list[Cell]) -> tuple[list[Cell], int]:
    """표는 위->아래, 왼->오른쪽 순서로 빈칸 없이 채워진다. 첫 빈칸 이후는 제외."""
    if not cells:
        return cells, 0
    occupied = {(c.col, c.row) for c in cells}
    c0 = min(c.col for c in cells)
    kept = []
    col, row = c0, 0
    while (col, row) in occupied:
        kept.append(next(c for c in cells if (c.col, c.row) == (col, row)))
        row += 1
        if row == ROWS:
            row, col = 0, col + 1
    return kept, len(cells) - len(kept)


def crop_region(img: np.ndarray, region: tuple[float, float, float, float] | None) -> np.ndarray:
    """region=(x, y, w, h): 0~1 사이면 이미지 비율, 1보다 크면 픽셀 좌표로 해석."""
    if not region:
        return img
    H, W = img.shape[:2]
    x, y, w, h = region
    if max(region) <= 1.0:
        x, y, w, h = x * W, y * H, w * W, h * H
    x0, y0 = max(0, int(x)), max(0, int(y))
    x1, y1 = min(W, int(x + w)), min(H, int(y + h))
    return img[y0:y1, x0:x1]


def extract_file(path: str | Path, region: tuple[float, float, float, float] | None = None,
                 upscale: float = 1.0) -> Extraction:
    data = np.fromfile(str(path), dtype=np.uint8)  # 한글 경로 지원
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        e = Extraction(path=str(path))
        e.warnings.append("이미지를 열 수 없습니다.")
        return e
    img = crop_region(img, region)
    if upscale and upscale != 1.0:  # 작은 표(예: 영상 캡처)는 확대하면 인식이 안정적
        img = cv2.resize(img, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    return extract_image(img, str(path))


def set_id(seq: str) -> str:
    return hashlib.sha1(seq.encode()).hexdigest()[:12]


IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def batch(folder: str | Path, out_csv: str | Path, review_csv: str | Path | None = None,
          region: tuple[float, float, float, float] | None = None, upscale: float = 1.0) -> dict:
    """폴더의 모든 이미지를 읽어 sets.csv(세트 단위, 중복 제거)에 추가한다."""
    folder, out_csv = Path(folder), Path(out_csv)
    existing: set[str] = set()
    if out_csv.exists():
        with open(out_csv, newline="", encoding="utf-8") as f:
            existing = {r["set_id"] for r in csv.DictReader(f)}
    new_file = not out_csv.exists()
    stats = {"images": 0, "added": 0, "duplicate": 0, "review": 0}
    review_rows = []
    with open(out_csv, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["set_id", "n", "sequence", "source"])
        for p in sorted(folder.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            stats["images"] += 1
            e = extract_file(p, region, upscale)
            seq = e.sequence
            if e.warnings:
                stats["review"] += 1
                review_rows.append([p.name, len(seq), seq, "; ".join(e.warnings)])
            if not seq:
                continue
            sid = set_id(seq)
            if sid in existing:
                stats["duplicate"] += 1
                continue
            existing.add(sid)
            w.writerow([sid, len(seq), seq, p.name])
            stats["added"] += 1
    if review_csv and review_rows:
        with open(review_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["file", "n", "sequence", "warnings"])
            w.writerows(review_rows)
    return stats


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="결과 표 이미지 -> sets.csv")
    ap.add_argument("folder")
    ap.add_argument("--out", default="data/sets.csv")
    ap.add_argument("--review", default="data/review.csv")
    ap.add_argument("--region", default=None,
                    help="인식 구간 x,y,w,h (픽셀, 또는 0~1 비율). 예: 7,795,555,128")
    ap.add_argument("--upscale", type=float, default=1.0, help="작은 표는 4 정도로 확대")
    a = ap.parse_args()
    region = tuple(float(v) for v in a.region.split(",")) if a.region else None
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    print(batch(a.folder, a.out, a.review, region, a.upscale))
