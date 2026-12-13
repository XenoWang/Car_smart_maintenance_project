"""用虚构凭证离线检查下载入口的代理日志。"""

import logging
import socket
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import Mock
from urllib.error import URLError

import pytest

from smart_maintenance.data import download

USERINFO = "fixture-user:fixture-pass%40word"
TAIL = "/fixture-path?access_token=fixture-query#fixture-fragment"
PROXY = f"http://{USERINFO}@proxy.invalid:8123{TAIL}"
ERROR_TEXT = f"fixture-exception: upstream proxy {PROXY}"


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path, caplog):
    def forbidden(*args, **kwargs):
        pytest.fail("离线用例尝试访问网络或启动子进程")

    caplog.set_level(logging.DEBUG)
    monkeypatch.setattr(socket, "getaddrinfo", forbidden)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(socket.socket, "connect_ex", forbidden)
    monkeypatch.setattr(subprocess, "Popen", forbidden)
    monkeypatch.setattr(download, "DATA_DIR", tmp_path)
    monkeypatch.setattr(download, "PROXY", PROXY)
    monkeypatch.setattr(download, "os", SimpleNamespace(environ={}))
    for name in ("DIRECT_FILES", "KAGGLE_DATASETS", "GIT_DATASETS"):
        monkeypatch.setattr(download, name, {})


def check_output(capfd, caplog, endpoint):
    out, err = capfd.readouterr()
    output = "\n".join((out, err, caplog.text))
    fields = [line.partition("| 代理: ")[2] for line in out.splitlines() if "| 代理: " in line]
    assert fields == [endpoint]
    for marker in (
        "fixture-user",
        "fixture-pass",
        "fixture-path",
        "fixture-query",
        "access_token=",
        "fixture-fragment",
        "fixture-exception",
    ):
        assert marker not in output
    return output


@pytest.mark.parametrize(
    ("proxy", "endpoint"),
    [
        (PROXY, "proxy.invalid:8123"),
        (f"{USERINFO}@[2001:db8::1]:1080{TAIL}", "[2001:db8::1]:1080"),
        (f"https://{USERINFO}@proxy.invalid{TAIL}", "proxy.invalid"),
        (f"http://{USERINFO}@proxy.invalid:bad{TAIL}", "（地址无效）"),
        (f"http://{USERINFO}@[broken{TAIL}", "（地址无效）"),
        ("", "无"),
    ],
    ids=["host-port", "ipv6", "no-port", "invalid-port", "invalid-ipv6", "disabled"],
)
def test_proxy_summary(monkeypatch, capfd, caplog, proxy, endpoint):
    monkeypatch.setattr(download, "PROXY", proxy)
    assert download.download_all() == []
    check_output(capfd, caplog, endpoint)


def test_direct_download_error(monkeypatch, capfd, caplog):
    monkeypatch.setattr(download, "DIRECT_FILES", {"direct": ("https://data.invalid/a", "a.zip")})
    opener = Mock()
    opener.open.side_effect = URLError(ERROR_TEXT)
    monkeypatch.setattr(download.urllib.request, "build_opener", lambda *handlers: opener)

    assert download.download_all() == ["direct"]
    assert "[fail] direct: URLError" in check_output(capfd, caplog, "proxy.invalid:8123")


@pytest.mark.parametrize("fallback_ok", [True, False], ids=["fallback-ok", "fallback-fails"])
def test_kaggle_fallback(monkeypatch, capfd, caplog, fallback_ok, tmp_path):
    monkeypatch.setattr(download, "KAGGLE_DATASETS", {"kaggle-data": "offline/dataset"})
    api = SimpleNamespace(dataset_download_files=Mock(side_effect=OSError(ERROR_TEXT)))
    # 旧版 kagglehub 返回缓存目录，成功时文件必须出现在配置的目标目录中。
    cache = tmp_path / "cache"
    cache.mkdir()
    (cache / "example.csv").write_bytes(b"value\n3\n")
    fallback = Mock(return_value=str(cache), side_effect=None if fallback_ok else RuntimeError(ERROR_TEXT))
    monkeypatch.setitem(sys.modules, "kaggle", SimpleNamespace(api=api))
    monkeypatch.setitem(sys.modules, "kagglehub", SimpleNamespace(dataset_download=fallback))

    assert download.download_all() == ([] if fallback_ok else ["kaggle-data"])
    output = check_output(capfd, caplog, "proxy.invalid:8123")
    assert "Kaggle API 不可用 (OSError)" in output
    if fallback_ok:
        assert "[ok] kagglehub" in output
        assert (tmp_path / "kaggle-data/example.csv").read_bytes() == b"value\n3\n"
    else:
        assert "[fail] kaggle-data: RuntimeError" in output
        assert not (tmp_path / "kaggle-data").exists()
    fallback.assert_called_once_with("offline/dataset")
    assert download.os.environ == {}


@pytest.mark.parametrize(
    ("outcome", "message"),
    [
        ("success", "[ok] repo 克隆完成"),
        ("exit-error", "[fail] repo: git 返回 7"),
        ("start-error", "[fail] repo: FileNotFoundError"),
    ],
)
def test_git_proxy_output(monkeypatch, capfd, caplog, outcome, message):
    monkeypatch.setattr(download, "GIT_DATASETS", {"repo": "https://git.invalid/repo"})
    calls = []

    def fake_run(cmd, *, check, env, stderr):
        calls.append((cmd, env))
        if outcome == "start-error":
            raise FileNotFoundError(ERROR_TEXT)
        if stderr not in (subprocess.DEVNULL, subprocess.PIPE):
            print(ERROR_TEXT, file=sys.stderr)
        code = 7 if outcome == "exit-error" else 0
        if code and check:
            raise subprocess.CalledProcessError(code, cmd, stderr=ERROR_TEXT)
        return subprocess.CompletedProcess(cmd, code, stderr=ERROR_TEXT)

    monkeypatch.setattr(download.subprocess, "run", fake_run)
    assert download.download_all() == ([] if outcome == "success" else ["repo"])
    output = check_output(capfd, caplog, "proxy.invalid:8123")
    assert message in output
    [(cmd, env)] = calls
    assert all("fixture-user" not in arg and "fixture-pass" not in arg for arg in cmd)
    assert PROXY in env.values()
