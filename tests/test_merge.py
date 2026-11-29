import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from baccarat.merge import merge  # noqa: E402
from baccarat.simulate import gen_sets, write_sets_csv  # noqa: E402


def _write(path, rows):
    with open(path, "w", newline="", encoding="utf-8-sig") as f:   # 엑셀이 붙이는 BOM 도 견디는지
        w = csv.writer(f)
        w.writerow(["set_id", "n", "sequence", "source"])
        for seq, src in rows:
            w.writerow(["x", len(seq), seq, src])


def test_merge_dedupes_validates_and_keeps_sources(tmp_path):
    a, b = gen_sets(5, seed=1), gen_sets(5, seed=2)
    _write(tmp_path / "kim.csv", [(s, "kim|siteA") for s in a])
    # 두 번째 참여자: 자기 세트 5개 + 김씨와 같은 테이블을 본 세트 2개(중복) + 형식 오류 + 짧은 세트
    rows = [(s, "lee|siteA") for s in b] + [(a[0], "lee|siteA"), (a[1].lower(), "lee|siteA"), ("PBX" * 20, "lee|siteA"), ("PB" * 5, "lee|siteA")]
    _write(tmp_path / "lee.csv", rows)
    out = tmp_path / "all.csv"
    r = merge([str(tmp_path)], str(out), min_len=55)
    assert r["unique"] == 10 and r["duplicate"] == 2 and r["invalid"] == 1 and r["out_of_range"] == 1
    assert r["by_source"] == {"kim|siteA": 5, "lee|siteA": 5} and r["duplicates_by_source"] == {"lee|siteA": 2}
    with open(out, encoding="utf-8") as f:
        rows_out = list(csv.DictReader(f))
    assert len(rows_out) == 10 and {x["sequence"] for x in rows_out} == set(a) | set(b)
    # 다시 합쳐도(출력 파일이 같은 폴더에 있어도) 결과가 같다
    r2 = merge([str(tmp_path)], str(out), min_len=55)
    assert r2["unique"] == 10


def test_merge_without_source_column_uses_filename(tmp_path):
    write_sets_csv(gen_sets(3, seed=4), str(tmp_path / "park.csv"))
    r = merge([str(tmp_path / "park.csv")], str(tmp_path / "o.csv"))
    assert r["unique"] == 3 and list(r["by_source"]) == ["sim"]
