"""加载边界检查，样本均为临时文件。"""

import gzip
from pathlib import Path
from zipfile import ZipFile

import pandas as pd
import pytest

from smart_maintenance.data.loaders import (
    load_cmapss,
    load_logistics,
    load_scania_aps,
    load_ved_dynamic,
    load_vehicle_maintenance,
    ved_trip_samples,
)


def test_repeated_targets_are_not_renamed_into_predictors(tmp_path: Path) -> None:
    path = tmp_path / "data.csv"
    path.write_text("Need_Maintenance,Need_Maintenance\n0,0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重复字段"):
        load_vehicle_maintenance(path)
    path.write_text("Maintenance_Required, Maintenance_Required\n1,1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="重复字段"):
        load_logistics(path)
    path.write_text('license\n"class",x,class\npos,1,pos\n', encoding="utf-8-sig")
    with pytest.raises(ValueError, match="重复字段"):
        load_scania_aps(path, tmp_path / "unused.csv")


def test_aps_cannot_ignore_a_missing_sensor_or_empty_table(tmp_path: Path) -> None:
    train = tmp_path / "train.csv"
    test = tmp_path / "test.csv"
    train.write_text("license\nclass,x,y\nneg,1,na\n", encoding="utf-8")
    test.write_text("class,x\npos,3\n", encoding="utf-8")
    with pytest.raises(ValueError, match="字段不一致"):
        load_scania_aps(train, test)
    test.write_text("class,x,y\n", encoding="utf-8")
    with pytest.raises(ValueError, match="没有样本"):
        load_scania_aps(train, test)


@pytest.mark.parametrize("row", ["1\x00wrong,8", "0,9\x00bad"])
def test_null_bytes_cannot_truncate_csv_fields(tmp_path: Path, row: str) -> None:
    path = tmp_path / "data.csv"
    path.write_text(f"Need_Maintenance,sensor\n0,3\n{row}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="NUL"):
        load_vehicle_maintenance(path)


@pytest.mark.parametrize("part", ["train", "test"])
@pytest.mark.parametrize("last", ["1 2", "1 1", "1 2.5", "-1 3"])
def test_cmapss_checks_cycle_order_per_engine(tmp_path: Path, part: str, last: str) -> None:
    def row(prefix):
        return prefix + " 0" * 24 + "\n"

    valid = row("1 2") + row("2 1") + row("1 3")
    for prefix in ("train", "test"):
        (tmp_path / f"{prefix}_FD001.txt").write_text(valid, encoding="ascii")
    (tmp_path / "RUL_FD001.txt").write_text("2\n0\n", encoding="ascii")
    assert load_cmapss(tmp_path)["test"]["cycle"].tolist() == [2, 1, 3]
    bad = row("1 2") + row("2 1") + row(last)
    (tmp_path / f"{part}_FD001.txt").write_text(bad, encoding="ascii")
    with pytest.raises(ValueError, match="周期"):
        load_cmapss(tmp_path)


def test_cmapss_rejects_silent_column_shift_and_mismatched_rul(tmp_path: Path) -> None:
    # 机组、循环、三个工况及二十一个传感器，共 26 列。
    row = " ".join(str(i) for i in range(1, 27))
    train = tmp_path / "train_FD001.txt"
    test = tmp_path / "test_FD001.txt"
    rul = tmp_path / "RUL_FD001.txt"
    train.write_text(row + " 27\n", encoding="utf-8")
    test.write_text(row + "\n", encoding="utf-8")
    rul.write_text("8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="列数"):
        load_cmapss(tmp_path)
    train.write_text(row + "\n", encoding="utf-8")
    data = load_cmapss(tmp_path)
    assert data["train"].loc[0, ["unit", "cycle", "s1", "s21"]].tolist() == [1, 2, 6, 26]
    assert data["rul"]["rul"].tolist() == [8]
    rul.write_text("8\n9\n", encoding="utf-8")
    with pytest.raises(ValueError, match="机组数"):
        load_cmapss(tmp_path)


@pytest.mark.parametrize("part", ["train", "test", "RUL"])
def test_cmapss_rejects_nul_after_valid_number(tmp_path: Path, part: str) -> None:
    # 删除损坏后缀就会得到一条完全合法的记录，不能让解析器静默截断数值。
    for name in ("train", "test", "RUL"):
        row = b"8" if name == "RUL" else b"1 " * 25 + b"8"
        suffix = b"\x00bad" if name == part else b""
        (tmp_path / f"{name}_FD001.txt").write_bytes(row + suffix + b"\n")
    with pytest.raises(ValueError, match="NUL"):
        load_cmapss(tmp_path)


def test_ved_temperature_aliases_agree_or_fill_gaps_on_both_paths(tmp_path: Path) -> None:
    frame = pd.DataFrame(
        {
            "VehId": 1,
            "Trip": 1,
            "Timestamp(ms)": [0, 200, 400, 600],
            "Vehicle Speed[km/h]": 60,
            "Engine RPM[RPM]": 900,
            "Absolute Load[%]": 35,
            "OAT[DegC]": [None, 6, -3, None],
            "Outside Air Temperature[DegC]": [0, None, -3, None],
        }
    )
    path = tmp_path / "VED_1_week.csv"
    frame.to_csv(path, index=False)
    weekly = load_ved_dynamic(tmp_path)
    direct = ved_trip_samples(frame)
    for readings in (weekly["OAT[DegC]"], direct["ambient_temp"]):
        assert readings.iloc[:3].tolist() == [0, 6, -3]
        assert pd.isna(readings.iloc[3])
    assert direct["t"].tolist() == [0, 0.2, 0.4, 0.6]
    assert pd.isna(frame.loc[0, "OAT[DegC]"])

    frame.loc[2, "Outside Air Temperature[DegC]"] = 7
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="冲突"):
        ved_trip_samples(frame)
    with pytest.raises(ValueError, match="冲突"):
        load_ved_dynamic(tmp_path)


@pytest.mark.parametrize("field", ["Engine RPM[RPM]", "Outside Air Temperature[DegC]"])
def test_ved_rejects_duplicate_raw_signals_before_alias_merge(field: str) -> None:
    raw = pd.DataFrame(
        {
            "VehId": 1,
            "Trip": 1,
            "Timestamp(ms)": [0, 200],
            "Vehicle Speed[km/h]": 60,
            "Engine RPM[RPM]": 900,
            "Absolute Load[%]": 30,
            "OAT[DegC]": 0,
            "Outside Air Temperature[DegC]": 0,
        }
    )
    with pytest.raises(ValueError, match="重名"):
        ved_trip_samples(pd.concat([raw, raw[[field]]], axis=1))


@pytest.mark.parametrize(
    ("field", "value", "message"),
    [
        ("Timestamp(ms)", 200 + 1j, "实数"),
        ("Timestamp(ms)", pd.Timedelta(milliseconds=200), "实数"),
        ("Vehicle Speed[km/h]", pd.Timestamp("2026-01-01"), "实数"),
        ("Engine RPM[RPM]", 900 + 1j, "实数"),
        ("Timestamp(ms)", pd.NA, "缺失"),
        ("Vehicle Speed[km/h]", pd.NA, "缺失"),
    ],
)
def test_ved_trip_samples_reject_lossy_or_missing_inputs(field, value, message) -> None:
    raw = pd.DataFrame(
        {
            "VehId": 1,
            "Trip": 1,
            "Timestamp(ms)": [0, 200],
            "Vehicle Speed[km/h]": 36,
            "Engine RPM[RPM]": 900,
            "Absolute Load[%]": 30,
            "OAT[DegC]": 10,
        }
    )
    raw[field] = pd.Series([raw.at[0, field], value], dtype=object)
    with pytest.raises(ValueError, match=message):
        ved_trip_samples(raw)


def test_ved_week_limit_is_numeric(tmp_path: Path) -> None:
    header = "VehId,Trip,Timestamp(ms),Vehicle Speed[km/h],Engine RPM[RPM],Absolute Load[%],OAT[DegC]\n"
    for week in [10, 2, 1]:
        (tmp_path / f"VED_{week}_week.csv").write_text(
            header + f"1,{week},0,0,800,30,12\n", encoding="ascii"
        )
    assert load_ved_dynamic(tmp_path, weeks=2)["Trip"].tolist() == [1, 2]
    # 第 10 周的别名不在前两周内，不能被切片掩盖。
    (tmp_path / "VED_010_week.csv").write_bytes((tmp_path / "VED_10_week.csv").read_bytes())
    for weeks in (2, None):
        with pytest.raises(ValueError, match="周号冲突"):
            load_ved_dynamic(tmp_path, weeks=weeks)


def test_ved_validates_each_week_before_combining(tmp_path: Path) -> None:
    header = "VehId,Trip,Timestamp(ms),Vehicle Speed[km/h],Engine RPM[RPM],Absolute Load[%]"
    (tmp_path / "VED_171101_week.csv").write_text(
        header + ",OAT[DegC]\n1,1,0,0,800,30,12\n", encoding="utf-8"
    )
    (tmp_path / "VED_171108_week.csv").write_text(
        header + "\n1,2,0,0,800,30\n", encoding="utf-8"
    )
    assert load_ved_dynamic(tmp_path, weeks=1)["OAT[DegC]"].tolist() == [12]
    with pytest.raises(KeyError, match="OAT"):
        load_ved_dynamic(tmp_path)


def test_compressed_csv_headers_are_checked_before_pandas_renaming(tmp_path: Path) -> None:
    vehicle = tmp_path / "vehicles.csv.gz"
    vehicle.write_bytes(gzip.compress(b" signal ,Need_Maintenance\n7,1\n8,0\n"))
    expected = pd.DataFrame({"signal": [7, 8], "Need_Maintenance": [1, 0]})
    pd.testing.assert_frame_equal(load_vehicle_maintenance(vehicle), expected)
    vehicle.write_bytes(gzip.compress(b"Need_Maintenance, Need_Maintenance \n1,1\n"))
    with pytest.raises(ValueError, match="重复"):
        load_vehicle_maintenance(vehicle)

    logistics = tmp_path / "logistics.zip"
    with ZipFile(logistics, "w") as archive:
        archive.writestr("logistics.csv", "Maintenance_Required, Maintenance_Cost \n0,75\n")
    assert load_logistics(logistics).iloc[0].to_dict() == {
        "Maintenance_Required": 0,
        "Maintenance_Cost": 75,
    }


def test_compressed_aps_license_does_not_hide_header(tmp_path: Path) -> None:
    train, test = tmp_path / "train.csv.gz", tmp_path / "test.csv.gz"
    train.write_bytes(gzip.compress(b'license\nterms\n"class",reading\nneg,na\npos,8\n'))
    test.write_bytes(gzip.compress(b"license\nclass,reading\npos,5\n"))
    training, held_out = load_scania_aps(train, test)
    assert training["class"].tolist() == ["neg", "pos"]
    assert pd.isna(training.at[0, "reading"])
    assert held_out.iloc[0].to_dict() == {"class": "pos", "reading": 5}


def test_extra_field_must_not_shift_labels_into_an_index(tmp_path: Path) -> None:
    path = tmp_path / "extra.csv"
    path.write_text("Need_Maintenance,signal\n1,0,7\n0,1,8\n", encoding="utf-8")
    with pytest.raises(ValueError, match="列数与表头不一致"):
        load_vehicle_maintenance(path)


@pytest.mark.parametrize("later_row", ["0", "0,8,9"])
def test_bad_width_after_a_valid_record_is_rejected(tmp_path: Path, later_row: str) -> None:
    path = tmp_path / "later.csv.gz"
    content = f"Need_Maintenance,signal\n1,7\n{later_row}\n"
    path.write_bytes(gzip.compress(content.encode("utf-8")))
    with pytest.raises(ValueError, match="第 3 行"):
        load_vehicle_maintenance(path)


def test_quoted_multiline_field_and_explicit_missing_value_are_valid(tmp_path: Path) -> None:
    path = tmp_path / "quoted.csv"
    path.write_bytes(b'Need_Maintenance,description,signal\n1,"a,b\nc",9\n0,plain,\n')
    table = load_vehicle_maintenance(path)
    assert table["Need_Maintenance"].tolist() == [1, 0]
    assert table["description"].tolist() == ["a,b\nc", "plain"]
    assert table.at[0, "signal"] == 9
    assert pd.isna(table.at[1, "signal"])


@pytest.mark.parametrize("value", ["invalid", "inf", "-1", "0.5"])
def test_cmapss_invalid_remaining_lifetime(tmp_path: Path, value: str) -> None:
    for prefix in ("train", "test"):
        (tmp_path / f"{prefix}_FD001.txt").write_text("1 " * 26 + "\n", encoding="utf-8")
    (tmp_path / "RUL_FD001.txt").write_text(value + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="C-MAPSS"):
        load_cmapss(tmp_path)
