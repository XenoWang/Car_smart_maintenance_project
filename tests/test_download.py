"""下载、解压和退出状态。只传送内存或临时目录中的合成文件。"""

import io
import socket
import subprocess
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import py7zr
import pytest
from typer.testing import CliRunner

from smart_maintenance.cli import app
from smart_maintenance.data import download
from smart_maintenance.data.loaders import load_scania_aps


@pytest.fixture(autouse=True)
def isolated_downloads(tmp_path: Path, monkeypatch) -> None:
    def forbidden(*args, **kwargs):
        pytest.fail("离线下载用例禁止真实网络和子进程")

    monkeypatch.setenv("SM_DATA_DIR", str(tmp_path / "nested/data"))
    monkeypatch.setattr(download, "PROXY", "")
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)


def test_recover_corrupt_zip_and_keep_existing_bytes_on_short_read(tmp_path: Path, monkeypatch) -> None:
    destination = tmp_path / "nested/data/scania-aps"
    destination.mkdir(parents=True)
    archive = destination / "aps_failure.zip"
    archive.write_bytes(b"partial")
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as payload:
        payload.writestr("aps_failure_training_set.csv", "class,value\nneg,1\n")
        payload.writestr("aps_failure_test_set.csv", "class,value\npos,7\n")

    def response(data: bytes):
        body = io.BytesIO(data)
        body.headers = {"Content-Length": str(len(buffer.getvalue()))}
        return body

    opener = Mock()
    opener.open.side_effect = [response(b"cut"), response(buffer.getvalue())]
    monkeypatch.setattr(download.urllib.request, "build_opener", lambda *a: opener)
    assert download.download_all(only=["scania-aps"]) == ["scania-aps"]
    assert archive.read_bytes() == b"partial"
    assert list(destination.iterdir()) == [archive]
    assert download.download_all(only=["scania-aps"]) == []
    assert (destination / "aps_failure_test_set.csv").read_bytes() == b"class,value\npos,7\n"
    assert download.download_all(only=["scania-aps"]) == []
    assert opener.open.call_count == 2


def test_kagglehub_destination_and_missing_dataset_file(tmp_path: Path, monkeypatch) -> None:
    api = SimpleNamespace(dataset_download_files=Mock(side_effect=OSError("offline")))
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api))
    name = "vehicle-maintenance-data"
    dest = tmp_path / "nested/data" / name
    expected = "vehicle_maintenance_data.csv"
    members = iter(["other.csv", expected])

    def local_hub(handle, *, output_dir):
        directory = Path(output_dir)
        directory.mkdir()
        (directory / next(members)).write_bytes(b"Need_Maintenance\n1\n")
        return output_dir

    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(dataset_download=local_hub))
    assert download.download_all(only=[name]) == [name]
    assert not dest.exists()
    assert download.download_all(only=[name]) == []
    assert (dest / expected).read_bytes() == b"Need_Maintenance\n1\n"
    assert download.download_all(only=[name]) == []
    assert api.dataset_download_files.call_count == 2


def test_cmapss_rejects_corrupt_cache_and_bad_replacement(tmp_path: Path, monkeypatch) -> None:
    name = "nasa-cmapss"
    cache = tmp_path / "nested/data" / name
    cache.mkdir(parents=True)
    row = " ".join(["1", "1", *(["0"] * 24)]) + "\n"

    def write_data(directory: Path, rul: str) -> None:
        for subset in ("FD001", "FD002", "FD003", "FD004"):
            for part in ("train", "test"):
                (directory / f"{part}_{subset}.txt").write_text(row, encoding="ascii")
            (directory / f"RUL_{subset}.txt").write_text(
                rul if subset == "FD004" else "12\n", encoding="ascii"
            )

    # 每个测试子集只有一台机组，最后一个文件先残缺，再提供两行寿命，最后提供正确值。
    write_data(cache, "partial\n")
    replacements = iter(["12\n13\n", "17\n"])

    def fetch(handle, *, path, unzip):
        write_data(Path(path), next(replacements))

    api = SimpleNamespace(dataset_download_files=Mock(side_effect=fetch))
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api))
    assert download.download_all(only=[name]) == [name]
    assert (cache / "RUL_FD004.txt").read_text(encoding="ascii") == "partial\n"
    assert download.download_all(only=[name]) == []
    assert (cache / "RUL_FD004.txt").read_text(encoding="ascii") == "17\n"
    assert download.download_all(only=[name]) == []
    assert api.dataset_download_files.call_count == 2


def test_incomplete_aps_archive_cannot_mix_with_previous_files(tmp_path: Path, monkeypatch) -> None:
    directory = tmp_path / "nested/data/scania-aps"
    directory.mkdir(parents=True)
    previous = directory / "aps_failure_test_set.csv"
    previous.write_bytes(b"class,x\nneg,7\n")
    # 压缩结构正常，但只有训练表。目标目录中已有旧测试表不能使此次下载成功。
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, "w") as archive:
        archive.writestr("aps_failure_training_set.csv", b"class,x\npos,4\n")
    response = io.BytesIO(stream.getvalue())
    response.headers = {}
    opener = Mock()
    opener.open.return_value = response
    monkeypatch.setattr(download.urllib.request, "build_opener", lambda *args: opener)
    assert download.download_all(only=["scania-aps"]) == ["scania-aps"]
    assert previous.read_bytes() == b"class,x\nneg,7\n"
    assert list(directory.iterdir()) == [previous]


def test_aps_batch_checks_matching_headers_before_publication(tmp_path: Path, monkeypatch) -> None:
    folder = tmp_path / "nested/data/scania-aps"
    folder.mkdir(parents=True)
    archive = folder / "aps_failure.zip"
    train = folder / "aps_failure_training_set.csv"
    test = folder / "aps_failure_test_set.csv"
    old = {archive: b"interrupted", train: b"class,x\nneg,1\n", test: b"class,x\npos,2\n"}
    for path, content in old.items():
        path.write_bytes(content)

    def response(test_body: str):
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as payload:
            payload.writestr(train.name, "license\nclass,x,y\nneg,3,4\n")
            payload.writestr(test.name, test_body)
        stream = io.BytesIO(buffer.getvalue())
        stream.headers = {}
        return stream

    # 同宽但不同名的传感器不得覆盖任何旧文件。重排列和标签位置后应能正常加载。
    opener = Mock()
    opener.open.side_effect = [
        response("class,x,z\npos,5,6\n"),
        response('license\n y ,x,"class"\n6,5,pos\n'),
    ]
    monkeypatch.setattr(download.urllib.request, "build_opener", lambda *args: opener)
    assert download.download_all(only=["scania-aps"]) == ["scania-aps"]
    assert {path: path.read_bytes() for path in folder.iterdir()} == old
    assert download.download_all(only=["scania-aps"]) == []
    loaded_train, loaded_test = load_scania_aps(train, test)
    assert loaded_train.to_dict("records") == [{"class": "neg", "x": 3, "y": 4}]
    assert loaded_test.to_dict("records") == [{"class": "pos", "x": 5, "y": 6}]
    assert download.download_all(only=["scania-aps"]) == []
    assert opener.open.call_count == 2


def test_identical_aps_splits_never_replace_existing_data(tmp_path: Path, monkeypatch) -> None:
    folder = tmp_path / "nested/data/scania-aps"
    folder.mkdir(parents=True)
    archive = folder / "aps_failure.zip"
    train = folder / "aps_failure_training_set.csv"
    test = folder / "aps_failure_test_set.csv"

    def package(first: bytes, second: bytes) -> bytes:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as payload:
            payload.writestr(train.name, first)
            payload.writestr(test.name, second)
        return buffer.getvalue()

    # 两表各自有完整表头和两类样本。内容相同仍须在解压及下载替换前拒绝。
    first = b"class,x\nneg,1\npos,2\n"
    second = b"class,x\nneg,3\npos,4\n"
    old = {archive: package(first, first), train: b"class,x\nneg,7\n", test: b"class,x\npos,9\n"}
    for path, body in old.items():
        path.write_bytes(body)
    with pytest.raises(ValueError, match="完全相同"):
        download.unzip_file(archive, folder)
    assert {path: path.read_bytes() for path in folder.iterdir()} == old

    valid = package(first, second)
    responses = [io.BytesIO(package(second, second)), io.BytesIO(valid)]
    for response in responses:
        response.headers = {}
    opener = Mock()
    opener.open.side_effect = responses
    monkeypatch.setattr(download.urllib.request, "build_opener", lambda *args: opener)
    assert download.download_all(only=["scania-aps"]) == ["scania-aps"]
    assert {path: path.read_bytes() for path in folder.iterdir()} == old
    # 等长但内容不同的表可发布，并可在第二次请求时复用。
    assert download.download_all(only=["scania-aps"]) == []
    assert archive.read_bytes() == valid
    assert train.read_bytes() == first and test.read_bytes() == second
    assert download.download_all(only=["scania-aps"]) == []
    assert opener.open.call_count == 2


@pytest.mark.parametrize("bad_part", ["train", "test"])
def test_aps_invalid_later_label_cannot_be_reused_or_published(
    tmp_path: Path, monkeypatch, bad_part: str
) -> None:
    folder = tmp_path / "nested/data/scania-aps"
    folder.mkdir(parents=True)
    archive = folder / "aps_failure.zip"
    train = folder / "aps_failure_training_set.csv"
    test = folder / "aps_failure_test_set.csv"

    def payload(last: str | None) -> bytes:
        train_end = last if last and bad_part == "train" else "pos"
        test_end = last if last and bad_part == "test" else "1.0"
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as package:
            package.writestr(train.name, f"class,x\nneg,1\n{train_end},2\n")
            package.writestr(test.name, f"x,class\n3,0.0\n4,{test_end}\n")
        return buffer.getvalue()

    # 包结构和首行均有效。缓存的未知标签和替换包中的越界标签都不能进入解压阶段。
    old = {archive: payload("unknown"), train: b"class,x\nneg,7\n", test: b"class,x\npos,9\n"}
    for path, content in old.items():
        path.write_bytes(content)
    valid = payload(None)
    responses = [io.BytesIO(payload("2")), io.BytesIO(valid)]
    for response in responses:
        response.headers = {}
    opener = Mock()
    opener.open.side_effect = responses
    monkeypatch.setattr(download.urllib.request, "build_opener", lambda *args: opener)
    assert download.download_all(only=["scania-aps"]) == ["scania-aps"]
    assert {path: path.read_bytes() for path in folder.iterdir()} == old
    assert download.download_all(only=["scania-aps"]) == []
    assert archive.read_bytes() == valid
    loaded_train, loaded_test = load_scania_aps(train, test)
    assert loaded_train["class"].tolist() == ["neg", "pos"]
    assert loaded_test["class"].tolist() == [0.0, 1.0]
    assert download.download_all(only=["scania-aps"]) == []
    assert opener.open.call_count == 2


def test_ved_checkout_without_parts_is_not_complete(tmp_path: Path) -> None:
    (tmp_path / "nested/data/VED/.git").mkdir(parents=True)
    assert download.download_all(only=["VED"]) == ["VED"]


def test_damaged_later_row_cannot_replace_existing_files(tmp_path: Path, monkeypatch) -> None:
    folder = tmp_path / "nested/data/scania-aps"
    folder.mkdir(parents=True)
    previous = folder / "aps_failure_training_set.csv"
    previous.write_bytes(b"class,sensor\nneg,7\n")
    payload = io.BytesIO()
    with zipfile.ZipFile(payload, "w") as archive:
        archive.writestr("aps_failure_training_set.csv", "class,sensor\npos,1\nneg\n")
        archive.writestr("aps_failure_test_set.csv", "class,sensor\npos,2\n")
    response = io.BytesIO(payload.getvalue())
    response.headers = {}
    opener = Mock()
    opener.open.return_value = response
    monkeypatch.setattr(download.urllib.request, "build_opener", lambda *args: opener)
    assert download.download_all(only=["scania-aps"]) == ["scania-aps"]
    assert list(folder.iterdir()) == [previous]
    assert previous.read_bytes() == b"class,sensor\nneg,7\n"


def test_archive_destination_conflict_detected_before_replacing_files(tmp_path: Path) -> None:
    bundle = tmp_path / "example.zip"
    existing = tmp_path / "first.csv"
    existing.write_bytes(b"original contents")
    with zipfile.ZipFile(bundle, "w") as archive:
        archive.writestr("first.csv", b"replacement")
        archive.writestr("other", b"file")
        archive.writestr("other/second.csv", b"value")
    with pytest.raises(ValueError, match="冲突"):
        download.unzip_file(bundle, tmp_path)
    assert existing.read_bytes() == b"original contents"
    assert not (tmp_path / "other").exists()


@pytest.mark.parametrize(
    ("dataset", "file", "target"),
    [
        ("vehicle-maintenance-data", "vehicle_maintenance_data.csv", "Need_Maintenance"),
        (
            "logistics-vehicle-maintenance",
            "logistics_dataset_with_maintenance_required.csv",
            "Maintenance_Required",
        ),
    ],
)
@pytest.mark.parametrize("valid_rows", ["2,No\n3,YES\n", "2,0.0\n3,1.0\n"])
def test_kaggle_checks_all_binary_labels_before_replacement(
    tmp_path: Path, monkeypatch, dataset: str, file: str, target: str, valid_rows: str
) -> None:
    destination = tmp_path / "nested/data" / dataset / file
    destination.parent.mkdir(parents=True)
    header = f"signal,{target}\n"
    old = (header + "1,0\n2,unknown\n").encode()
    destination.write_bytes(old)
    valid = (header + valid_rows).encode()
    replacements = iter([(header + "1,0.0\n2,0.5\n").encode(), valid])

    def fetch(handle, *, path, unzip):
        (Path(path) / file).write_bytes(next(replacements))

    api = SimpleNamespace(dataset_download_files=Mock(side_effect=fetch))
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api))
    assert download.download_all(only=[dataset]) == [dataset]
    assert destination.read_bytes() == old
    assert download.download_all(only=[dataset]) == []
    assert destination.read_bytes() == valid
    assert download.download_all(only=[dataset]) == []
    assert api.dataset_download_files.call_count == 2


def test_header_only_kaggle_cache_is_replaced(tmp_path: Path, monkeypatch) -> None:
    name = "vehicle-maintenance-data"
    file = tmp_path / "nested/data" / name / "vehicle_maintenance_data.csv"
    file.parent.mkdir(parents=True)
    file.write_bytes(b"Need_Maintenance\n")

    def provide_dataset(handle, *, path, unzip):
        (Path(path) / file.name).write_bytes(b"Need_Maintenance\n0\n")

    api = SimpleNamespace(dataset_download_files=provide_dataset)
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api))
    assert download.download_all(only=[name]) == []
    assert file.read_bytes() == b"Need_Maintenance\n0\n"


def _write_overlapping_weeks(data: Path, second_copy: bytes) -> None:
    data.mkdir(parents=True)
    for part, shared in ((1, b"week-A"), (2, second_copy)):
        with py7zr.SevenZipFile(data / f"VED_DynamicData_Part{part}.7z", "w") as archive:
            archive.writestr(f"part-{part}".encode(), f"VED_{part}_week.csv")
            archive.writestr(shared, "VED_3_week.csv")


@pytest.mark.parametrize("hide_crc", [False, True])
def test_conflicting_ved_volumes_leave_all_weeks_untouched(
    tmp_path: Path, monkeypatch, hide_crc: bool
) -> None:
    data = tmp_path / "VED/Data"
    _write_overlapping_weeks(data, b"week-B")
    dynamic = data.parent / "DynamicData"
    dynamic.mkdir()
    old = {"VED_1_week.csv": b"old", "VED_3_week.csv": b"week-A", "notes.txt": b"keep"}
    for name, body in old.items():
        (dynamic / name).write_bytes(body)
    if hide_crc:
        # 两份同名周表等长，已有缓存恰好匹配第一卷。隐藏目录校验码后仍要比对解压内容。
        metadata = py7zr.SevenZipFile.list

        def without_crc(archive):
            return [
                SimpleNamespace(
                    filename=item.filename,
                    uncompressed=item.uncompressed,
                    is_directory=item.is_directory,
                )
                for item in metadata(archive)
            ]

        monkeypatch.setattr(py7zr.SevenZipFile, "list", without_crc)
    with pytest.raises(ValueError, match="冲突"):
        download.extract_ved(data)
    assert {p.name: p.read_bytes() for p in dynamic.iterdir()} == old


@pytest.mark.parametrize("cached_alias", [False, True])
def test_ved_numeric_week_alias_blocks_batch_before_publication(
    tmp_path: Path, cached_alias: bool
) -> None:
    data = tmp_path / "VED/Data"
    data.mkdir(parents=True)
    dynamic = data.parent / "DynamicData"
    dynamic.mkdir()
    old = {"VED_1_week.csv": b"old"}
    if cached_alias:
        old["VED_02_week.csv"] = b"same"
    for name, body in old.items():
        (dynamic / name).write_bytes(body)
    # 不同拼法即使字节一致也会导致同一周被合并两次。
    with py7zr.SevenZipFile(data / "VED_DynamicData_Part1.7z", "w") as archive:
        archive.writestr(b"new", "VED_1_week.csv")
        if not cached_alias:
            archive.writestr(b"same", "VED_02_week.csv")
    with py7zr.SevenZipFile(data / "VED_DynamicData_Part2.7z", "w") as archive:
        archive.writestr(b"same", "VED_2_week.csv")
    with pytest.raises(ValueError, match="周号冲突"):
        download.extract_ved(data)
    assert {path.name: path.read_bytes() for path in dynamic.iterdir()} == old


def test_ved_directory_in_second_volume_blocks_all_replacements(tmp_path: Path) -> None:
    data = tmp_path / "VED/Data"
    _write_overlapping_weeks(data, b"week-A")
    dynamic = data.parent / "DynamicData"
    conflict = dynamic / "VED_2_week.csv"
    conflict.mkdir(parents=True)
    (conflict / "notes.txt").write_bytes(b"keep")
    first = dynamic / "VED_1_week.csv"
    first.write_bytes(b"old")
    # 后卷的目标已是目录，不能先更新第一卷或写出两卷共有的周表。
    with pytest.raises(ValueError, match="冲突"):
        download.extract_ved(data)
    assert first.read_bytes() == b"old"
    assert (conflict / "notes.txt").read_bytes() == b"keep"
    assert set(dynamic.iterdir()) == {first, conflict}


def test_ved_without_crc_repairs_equal_length_corruption(tmp_path: Path, monkeypatch) -> None:
    data = tmp_path / "VED/Data"
    _write_overlapping_weeks(data, b"week-A")
    dynamic = data.parent / "DynamicData"
    dynamic.mkdir()
    # 第一卷独有的周表和真实内容等长。仅隐藏目录中的校验码，保留真实解压。
    (dynamic / "VED_1_week.csv").write_bytes(b"part-X")
    metadata = py7zr.SevenZipFile.list

    def without_crc(archive):
        return [
            SimpleNamespace(
                filename=item.filename,
                uncompressed=item.uncompressed,
                is_directory=item.is_directory,
                crc32=None,
            )
            for item in metadata(archive)
        ]

    monkeypatch.setattr(py7zr.SevenZipFile, "list", without_crc)
    download.extract_ved(data)
    assert (dynamic / "VED_1_week.csv").read_bytes() == b"part-1"
    assert (dynamic / "VED_2_week.csv").read_bytes() == b"part-2"
    assert (dynamic / "VED_3_week.csv").read_bytes() == b"week-A"


def test_identical_ved_week_is_shared_without_losing_either_volume(tmp_path: Path) -> None:
    data = tmp_path / "VED/Data"
    _write_overlapping_weeks(data, b"week-A")
    expected = {
        "VED_1_week.csv": b"part-1",
        "VED_2_week.csv": b"part-2",
        "VED_3_week.csv": b"week-A",
    }
    for _ in range(2):
        download.extract_ved(data)
        assert {p.name: p.read_bytes() for p in (data.parent / "DynamicData").iterdir()} == expected


def test_ved_repairs_partial_extraction_and_requires_both_parts(tmp_path: Path) -> None:
    data = tmp_path / "nested/data/VED/Data"
    data.mkdir(parents=True)
    dynamic = data.parent / "DynamicData"
    dynamic.mkdir()
    first = dynamic / "VED_171101_week.csv"
    first.write_bytes(b"bad")
    for part, date in [(1, "171101"), (2, "171108")]:
        with py7zr.SevenZipFile(data / f"VED_DynamicData_Part{part}.7z", "w") as archive:
            archive.writestr(b"one" if part == 1 else b"two", f"VED_{date}_week.csv")
        if part == 1:
            with pytest.raises(FileNotFoundError, match="Part2"):
                download.extract_ved()
    download.extract_ved()
    assert first.read_bytes() == b"one"
    assert (dynamic / "VED_171108_week.csv").read_bytes() == b"two"


@pytest.mark.parametrize(("failed", "extraction_error", "code"), [([], False, 0), (["x"], False, 1), ([], True, 1)])
def test_data_cli_propagates_failures(monkeypatch, failed, extraction_error, code) -> None:
    monkeypatch.setattr(download, "download_all", lambda: list(failed))
    extract = Mock(side_effect=OSError("offline") if extraction_error else None)
    monkeypatch.setattr(download, "extract_ved", extract)
    result = CliRunner().invoke(app, ["data"])
    assert result.exit_code == code
    if extraction_error:
        assert "VED 解压失败" in result.output
    if code:
        assert isinstance(result.exception, SystemExit)
