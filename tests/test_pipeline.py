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
    with open(out, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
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


def test_predict_prefix_behaviour():
    sets = gen_sets(400, seed=21)
    assert "관찰" in A.predict_prefix("PBP", sets)["verdict"]
    r = A.predict_prefix(sets[0][:6], sets)
    assert r["matched_sets"] >= 1 and abs(sum(r["probs"].values()) - 1) < 0.01
    # 일치가 없으면 이론 확률로 표시
    r12 = A.predict_prefix("B" * 12, [s for s in sets if not s.startswith("B" * 12)])
    assert r12["matched_sets"] == 0 and r12["probs"]["B"] == round(float(A.THEORY[0]), 4)


def test_prefix_vs_chance_fair_data():
    r = A.prefix_vs_chance(gen_sets(500, seed=31), 6, sims=60)
    assert r["p_two_sided"] > 0.001


def test_user_defined_prefix_length():
    sets = gen_sets(300, seed=41)
    hist = sets[0][:14]
    # 앞 6판만 기준으로 비교하면 12판 기준보다 일치 세트가 같거나 많다
    n6 = len(A.match_prefix(hist, sets, 6))
    n12 = len(A.match_prefix(hist, sets, 12))
    assert n6 >= n12 >= 1
    r = A.predict_prefix(hist, sets, min_n=1, start=6, length=6)
    assert r["length"] == 6 and r["matched_sets"] == n6
    # 기록이 기준 판 수보다 짧으면 관찰만
    assert "관찰" in A.predict_prefix(hist[:8], sets, length=12)["verdict"]
    # 사용자 지정 판 수로 리포트
    rep = A.full_report(sets, ks=(3,), sims=20, prefix_lens=(6, 9, 18))
    assert "앞 9판" in rep and "앞 18판" in rep


def draw_ring_plate(seq: str, pitch=88, rad=34, cut_left=0.35) -> np.ndarray:
    """연한 속 + 진한 테두리 원(일부 사이트 스타일), 서로 붙어 있고 맨 왼쪽 열이 잘린 이미지."""
    ncols = (len(seq) + ROWS - 1) // ROWS
    w, h = pitch * (ncols + 8), pitch * ROWS
    img = np.full((h, w, 3), 225, np.uint8)
    for i, ch in enumerate(seq):
        col, row = divmod(i, ROWS)
        cx, cy = int(pitch * (col + 0.5 - cut_left)), pitch // 2 + row * pitch
        cv2.circle(img, (cx, cy), rad, (235, 215, 190) if ch == "P" else (200, 205, 235) if ch == "B" else (200, 230, 200), -1)
        cv2.circle(img, (cx, cy), rad, COL[ch], 6)
    return img


def test_lattice_mode_reads_pale_merged_cut_columns():
    seq = "PPPBPPTPTPBPPP"
    e = extract_image(draw_ring_plate(seq))
    assert e.sequence == seq, (e.sequence, e.warnings)


def test_region_crop_ignores_surroundings(tmp_path):
    seq = "PPPBPPTPTPBPPP"
    plate = draw_ring_plate(seq)
    # 표 주변에 방해 요소(파란 테두리, 다른 색 영역) 추가
    pad = 60
    canvas = np.full((plate.shape[0] + 2 * pad, plate.shape[1] + 2 * pad, 3), (30, 90, 160), np.uint8)
    canvas[pad:-pad, pad:-pad] = plate
    cv2.rectangle(canvas, (pad - 8, pad - 8), (canvas.shape[1] - pad + 8, canvas.shape[0] - pad + 8), (220, 60, 60), 8)
    f = tmp_path / "frame.png"
    cv2.imwrite(str(f), canvas)
    from baccarat.extract import extract_file
    e = extract_file(f, region=(pad, pad, plate.shape[1], plate.shape[0]))
    assert e.sequence == seq, (e.sequence, e.warnings)


def test_lattice_ignores_small_color_noise_and_trailing_specks():
    seq = "PPPBPPTPTPBPPP"
    img = draw_ring_plate(seq)
    rng = np.random.default_rng(5)
    h, w = img.shape[:2]
    for _ in range(60):  # 격자선의 색 번짐 같은 작은 조각
        cx, cy = int(rng.integers(0, w)), int(rng.integers(0, h))
        cv2.circle(img, (cx, cy), 4, COL["PBT"[int(rng.integers(0, 3))]], -1)
    # 표 끝 바깥의 외딴 점 (빈 칸 뒤): 노이즈로 제외돼야 한다
    e = extract_image(img)
    assert e.sequence.startswith(seq), (e.sequence, e.warnings)
    assert len(e.sequence) <= len(seq) + 1
