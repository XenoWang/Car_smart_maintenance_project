"""加载边界检查，样本均为临时文件。"""

from pathlib import Path

import pytest

from smart_maintenance.data.loaders import (
    load_cmapss,
    load_logistics,
    load_scania_aps,
    load_ved_dynamic,
    load_vehicle_maintenance,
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
