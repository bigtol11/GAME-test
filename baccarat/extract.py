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


def extract_file(path: str | Path) -> Extraction:
    data = np.fromfile(str(path), dtype=np.uint8)  # 한글 경로 지원
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        e = Extraction(path=str(path))
        e.warnings.append("이미지를 열 수 없습니다.")
        return e
    return extract_image(img, str(path))


def set_id(seq: str) -> str:
    return hashlib.sha1(seq.encode()).hexdigest()[:12]


IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def batch(folder: str | Path, out_csv: str | Path, review_csv: str | Path | None = None) -> dict:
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
            e = extract_file(p)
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
    a = ap.parse_args()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    print(batch(a.folder, a.out, a.review))
