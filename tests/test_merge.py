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


def test_merge_supersedes_prefix_of_incomplete_and_keeps_complete_flag(tmp_path):
    full = gen_sets(1, seed=8)[0]
    short = full[:58]                                   # 한 사람이 58판째에 들어와서 저장한 같은 세트
    other = gen_sets(1, seed=9)[0][:57]                 # 다른 테이블의 미완결 세트(대체되지 않음)
    with open(tmp_path / "a.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set_id", "n", "sequence", "source", "complete"])
        w.writerow(["x", len(short), short, "A01", 0])
        w.writerow(["x", len(other), other, "A01", 0])
    with open(tmp_path / "b.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set_id", "n", "sequence", "source", "complete"])
        w.writerow(["x", len(full), full, "B02", 1])
    r = merge([str(tmp_path / "a.csv"), str(tmp_path / "b.csv")], str(tmp_path / "o.csv"))
    assert r["superseded"] == 1 and r["unique"] == 2 and r["incomplete"] == 1
    with open(tmp_path / "o.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert {x["sequence"]: x["complete"] for x in rows} == {full: "1", other: "0"}


def test_load_sets_only_complete(tmp_path):
    from baccarat.analyze import load_sets
    a, b = gen_sets(2, seed=5)
    with open(tmp_path / "s.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set_id", "n", "sequence", "source", "complete"])
        w.writerow(["x", len(a), a, "s", 1])
        w.writerow(["x", len(b), b[:57], "s", 0])
    assert load_sets(tmp_path / "s.csv") == [a, b[:57]]
    assert load_sets(tmp_path / "s.csv", only_complete=True) == [a]


def test_merge_drops_complete_prefix_of_same_set(tmp_path):
    """같은 세트를 55판·60판처럼 두 번 캡처해 둘 다 '완결'로 들어온 경우에도 한 세트로 센다."""
    full = gen_sets(1, seed=21)[0]
    with open(tmp_path / "a.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set_id", "n", "sequence", "source", "complete"])
        w.writerow(["x", 55, full[:55], "A", 1])
        w.writerow(["x", 60, full[:60], "A", 1])
    r = merge([str(tmp_path / "a.csv")], str(tmp_path / "o.csv"))
    assert r["unique"] == 1 and r["superseded"] == 1
    with open(tmp_path / "o.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert [x["sequence"] for x in rows] == [full[:60]]


def test_merge_drops_fragment_missing_first_column(tmp_path):
    """같은 세트인데 앞쪽 한 열(6판)이 잘려 읽힌 조각은 부분 문자열 중복으로 제거한다."""
    full = gen_sets(1, seed=31)[0]
    frag = full[6:]
    with open(tmp_path / "a.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set_id", "n", "sequence", "source", "complete"])
        w.writerow(["x", len(frag), frag, "A", 0])
        w.writerow(["x", len(full), full, "A", 1])
    r = merge([str(tmp_path / "a.csv")], str(tmp_path / "o.csv"))
    assert r["unique"] == 1 and r["superseded"] == 1
    with open(tmp_path / "o.csv", encoding="utf-8") as f:
        assert [x["sequence"] for x in csv.DictReader(f)] == [full]


def _w(path, rows):
    cols = ["set_id", "n", "sequence", "source", "complete", "start", "end", "table", "joined", "extra"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            w.writerow([r.get(c, "") for c in cols])


def test_merge_keeps_time_table_and_separates_same_game_from_reappearance(tmp_path):
    full = gen_sets(1, seed=41)[0]
    base = dict(sequence=full, n=len(full), source="A", complete=1, table="코리안 A")
    # 같은 테이블·같은 시간대에 두 사람이 기록 → 같은 게임(이중 기록)
    _w(tmp_path / "a.csv", [dict(base, start="2026-11-29T10:00:00.000Z", end="2026-11-29T10:40:00.000Z")])
    _w(tmp_path / "b.csv", [dict(base, source="B", start="2026-11-29T10:05:00.000Z", end="2026-11-29T10:41:00.000Z")])
    r = merge([str(tmp_path / "a.csv"), str(tmp_path / "b.csv")], str(tmp_path / "o.csv"))
    assert r["unique"] == 1 and r.get("multi_time_sets", 0) == 0
    with open(tmp_path / "o.csv", encoding="utf-8") as f:
        row = list(csv.DictReader(f))[0]
    assert row["table"] == "코리안 A" and row["start"].startswith("2026-11-29T10:00") and row["extra"] == ""
    # 몇 시간 뒤 다른 시각에 똑같은 세트가 다시 나타남 → 재등장으로 기록
    _w(tmp_path / "c.csv", [dict(base, source="C", start="2026-11-29T15:00:00.000Z", end="2026-11-29T15:40:00.000Z")])
    r = merge([str(tmp_path / "a.csv"), str(tmp_path / "b.csv"), str(tmp_path / "c.csv")], str(tmp_path / "o2.csv"))
    assert r["unique"] == 1 and r["multi_time_sets"] == 1
    with open(tmp_path / "o2.csv", encoding="utf-8") as f:
        row = list(csv.DictReader(f))[0]
    assert row["extra"].startswith("2026-11-29T15:00")
    # 다른 테이블에서 같은 시각에 같은 세트 → 재등장(다른 게임)
    _w(tmp_path / "d.csv", [dict(base, source="D", table="코리안 B", start="2026-11-29T10:10:00.000Z", end="2026-11-29T10:50:00.000Z")])
    r = merge([str(tmp_path / "a.csv"), str(tmp_path / "d.csv")], str(tmp_path / "o3.csv"))
    assert r["multi_time_sets"] == 1


def test_merge_old_format_without_time_columns_still_works(tmp_path):
    full = gen_sets(1, seed=42)[0]
    with open(tmp_path / "old.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["set_id", "n", "sequence", "source", "complete"])
        w.writerow(["x", len(full), full, "A", 1])
    r = merge([str(tmp_path / "old.csv")], str(tmp_path / "o.csv"))
    assert r["unique"] == 1
    with open(tmp_path / "o.csv", encoding="utf-8") as f:
        row = list(csv.DictReader(f))[0]
    assert row["start"] == "" and row["table"] == ""
