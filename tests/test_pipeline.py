"""파이프라인 테스트: 합성 결과표 이미지 -> 추출 -> CSV -> 분석."""
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baccarat import analyze as A  # noqa: E402
from baccarat.extract import ROWS, batch, extract_image  # noqa: E402
from baccarat.simulate import gen_sets  # noqa: E402

COL = {"P": (230, 100, 10), "B": (40, 40, 230), "T": (60, 180, 40)}  # BGR


def draw_plate(seq: str, pitch=70, rad=28, rotate=0.0, noise=0.0, faded_last=False, seed=0) -> np.ndarray:
    ncols = (len(seq) + ROWS - 1) // ROWS
    w, h = pitch * (ncols + 12) + 20, pitch * ROWS + 20
    img = np.full((h, w, 3), 245, np.uint8)
    for x in range(0, w, pitch):
        cv2.line(img, (x, 0), (x, h), (205, 205, 205), 1)
    for y in range(0, h, pitch):
        cv2.line(img, (0, y), (w, y), (205, 205, 205), 1)
    for i, ch in enumerate(seq):
        col, row = divmod(i, ROWS)
        cx, cy = 10 + pitch // 2 + col * pitch, 10 + pitch // 2 + row * pitch
        c = COL[ch]
        if faded_last and i == len(seq) - 1:
            c = tuple(int(0.45 * v + 0.55 * 245) for v in c)
        cv2.circle(img, (cx, cy), rad, c, -1)
        cv2.putText(img, ch, (cx - 10, cy + 9), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
        if i % 7 == 3:  # 페어 점
            cv2.circle(img, (cx - rad + 4, cy - rad + 4), 5, COL["B" if ch != "B" else "P"], -1)
    if rotate:
        m = cv2.getRotationMatrix2D((w / 2, h / 2), rotate, 1.0)
        img = cv2.warpAffine(img, m, (w, h), borderValue=(245, 245, 245))
    if noise:
        rng = np.random.default_rng(seed)
        img = np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.uint8)
    return img


def test_extract_exact_clean_and_skewed():
    sets = gen_sets(25, seed=7)
    for i, s in enumerate(sets):
        for rot, nz in ((0.0, 0.0), (2.0, 6.0)):
            img = draw_plate(s, rotate=rot, noise=nz, seed=i)
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 70])
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            e = extract_image(img)
            assert e.sequence == s, f"set {i} rot={rot}: {e.sequence} != {s} / {e.warnings}"


def test_batch_dedupe_and_csv(tmp_path):
    sets = gen_sets(5, seed=3)
    folder = tmp_path / "imgs"
    folder.mkdir()
    for i, s in enumerate(sets):
        cv2.imwrite(str(folder / f"{i:03d}.png"), draw_plate(s))
    cv2.imwrite(str(folder / "dup.png"), draw_plate(sets[0]))  # 중복
    out = tmp_path / "sets.csv"
    st = batch(folder, out, tmp_path / "review.csv")
    assert st == {"images": 6, "added": 5, "duplicate": 1, "review": 0}
    # 다시 돌려도 추가되지 않음(누적 안전)
    st2 = batch(folder, out)
    assert st2["added"] == 0 and st2["duplicate"] == 6
    rows = list(csv.DictReader(open(out, encoding="utf-8")))
    assert [r["sequence"] for r in rows] == sets


def test_short_set_is_flagged():
    e = extract_image(draw_plate("PBPTBTPPBPPPBPBPBPBPB"))
    assert e.sequence == "PBPTBTPPBPPPBPBPBPBPB"
    assert any("60~67" in w for w in e.warnings)


def test_analysis_fair_vs_biased():
    fair = gen_sets(600, seed=11)
    assert A.base_rates(fair)["p"] > 0.01
    assert A.holdout_validation(fair, 3)["significant_in_train"] == 0
    biased = gen_sets(600, seed=12, bias={"PPP": (0.30, 0.60, 0.10)})
    h = A.holdout_validation(biased, 3)
    assert h["significant_in_train"] >= 1 and h["replicated_p<0.05"] >= 1
