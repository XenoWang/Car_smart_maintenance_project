"""使用临时目录、合成元数据和替身传输，覆盖论文检索入口。"""

import importlib
import json
from pathlib import Path
from unittest.mock import Mock
from urllib.parse import urlsplit

import pytest


@pytest.fixture
def crawler(monkeypatch, tmp_path: Path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    module = importlib.import_module("crawl_papers")
    monkeypatch.setattr(module, "OUTPUT", tmp_path)
    monkeypatch.setattr(module, "build_opener", lambda *args: None)
    return module


def metadata(*titles: str) -> bytes:
    items = [
        {"title": [title], "issued": {"date-parts": [[2021]]}, "DOI": f"10.1234/EXAMPLE{i}"}
        for i, title in enumerate(titles)
    ]
    return json.dumps({"message": {"items": items}}).encode()


def test_two_indexes_keep_one_source_record_and_both_links(crawler, monkeypatch) -> None:
    feed = b"""<feed xmlns="http://www.w3.org/2005/Atom" xmlns:ax="http://arxiv.org/schemas/atom">
      <entry><id>http://arxiv.org/abs/2101.00001v2</id><title>Scania APS failure preprint</title>
      <published>2020-01-02T00:00:00Z</published><ax:doi>10.1234/example0</ax:doi></entry>
    </feed>"""
    calls = []

    def fetch(self, url):
        host = urlsplit(url).hostname
        calls.append(host)
        if host == "export.arxiv.org":
            return feed
        return metadata("Scania APS failure study", "Scania Component X failure prediction")

    monkeypatch.setattr(crawler.Client, "get", fetch)
    assert crawler.main(["--topics", "aps", "--sources", "arxiv", "crossref"]) == 0
    assert calls == ["export.arxiv.org", "api.crossref.org"]
    (run,) = crawler.OUTPUT.iterdir()
    report = json.loads((run / "papers.json").read_bytes())
    (paper,) = report["papers"]
    assert report["unique_matches"] == 1
    assert (paper["title"], paper["year"]) == ("Scania APS failure study", 2021)
    assert set(paper["sources"]) == {"arxiv", "crossref"}
    index = (run / "index.md").read_text(encoding="utf-8")
    assert "https://arxiv.org/abs/2101.00001v2" in index
    assert "https://doi.org/10.1234/example0" in index
    assert not list(run.glob("*.pdf"))


def test_same_title_different_dois_survive_null_metadata(crawler, monkeypatch) -> None:
    data = json.loads(metadata("Scania APS failure", "Scania APS failure"))
    items = data["message"]["items"]
    items[0]["author"] = None
    items.append({"title": ["Scania APS failure"], "DOI": "10.1234/missing", "issued": None})
    monkeypatch.setattr(crawler.Client, "get", Mock(return_value=json.dumps(data).encode()))
    assert crawler.main(["--topics", "aps", "--sources", "crossref"]) == 0
    (run,) = crawler.OUTPUT.iterdir()
    papers = json.loads((run / "papers.json").read_bytes())["papers"]
    assert {paper["doi"] for paper in papers} == {"10.1234/example0", "10.1234/example1"}


def test_only_requested_preprint_versions_are_published(crawler, monkeypatch) -> None:
    entries = "".join(
        f"<entry><id>https://arxiv.org/abs/{identifier}</id><title>Scania APS failure</title>"
        "<published>2021-01-01T00:00:00Z</published></entry>"
        for identifier in ("2101.00001v1", "2101.00001v2", "2101.00002v3")
    )
    feed = f'<feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'.encode()
    monkeypatch.setattr(crawler.Client, "get", Mock(return_value=feed))
    args = ["--arxiv-ids", "2101.00001v1", "2101.00001v2", "2101.00002v1"]
    assert crawler.main(args) == 1
    (run,) = crawler.OUTPUT.iterdir()
    report = json.loads((run / "papers.json").read_bytes())
    assert report["status"] == "partial" and "2101.00002v1" in report["errors"][0]
    assert {p["arxiv_id"] for p in report["papers"]} == {"2101.00001v1", "2101.00001v2"}


def test_exact_request_checks_output_after_limiting(crawler, monkeypatch) -> None:
    xml = b"""<feed xmlns="http://www.w3.org/2005/Atom">
    <entry><id>https://arxiv.org/abs/2101.00001v1</id><title>First</title>
    <published>2022-01-01T00:00:00Z</published></entry>
    <entry><id>https://arxiv.org/abs/2101.00002v2</id><title>Second</title>
    <published>2021-01-01T00:00:00Z</published></entry></feed>"""
    monkeypatch.setattr(crawler.Client, "get", Mock(return_value=xml))
    assert crawler.main(["--arxiv-ids", "2101.00001", "2101.00002v2", "--limit", "1"]) == 1
    (run,) = crawler.OUTPUT.iterdir()
    report = json.loads((run / "papers.json").read_bytes())
    assert report["status"] == "partial"
    assert [p["arxiv_id"] for p in report["papers"]] == ["2101.00001v1"]
    assert len(report["errors"]) == 1 and "2101.00002v2" in report["errors"][0]


def test_reading_list_marks_truncation(crawler) -> None:
    assert crawler.main(["--reading-list", "--limit", "1"]) == 1
    (run,) = crawler.OUTPUT.iterdir()
    report = json.loads((run / "papers.json").read_bytes())
    assert len(report["papers"]) == 1 and report["status"] == "partial"
    assert len(report["errors"]) == report["unique_matches"] - 1
    assert all("上限" in message for message in report["errors"])


@pytest.mark.parametrize("source", ["crossref", "arxiv"])
@pytest.mark.parametrize("all_bad", [False, True])
def test_invalid_year_isolated_within_source(crawler, monkeypatch, source, all_bad) -> None:
    # 只有中间一条损坏时，两侧的不同文献都应保留。全坏时不能报告为无匹配。
    titles = ["Scania APS failure A", "Scania APS failure B", "Scania APS failure C"]
    if source == "crossref":
        items = json.loads(metadata(*titles))["message"]["items"]
        items[1]["issued"]["date-parts"] = [["unknown"]]
        data = json.dumps({"message": {"items": items[1:2] if all_bad else items}}).encode()
        key, expected = "doi", {"10.1234/example0", "10.1234/example2"}
    else:
        entries = [
            f"<entry><id>https://arxiv.org/abs/2101.0000{i}v1</id><title>{title}</title>"
            f"<published>{year}-01-01T00:00:00Z</published></entry>"
            for i, (title, year) in enumerate(zip(titles, ["2021", "xxxx", "2021"], strict=True), 1)
        ]
        body = entries[1] if all_bad else "".join(entries)
        data = f'<feed xmlns="http://www.w3.org/2005/Atom">{body}</feed>'.encode()
        key, expected = "arxiv_id", {"2101.00001v1", "2101.00003v1"}

    monkeypatch.setattr(crawler.Client, "get", Mock(return_value=data))
    code = crawler.main(["--topics", "aps", "--sources", source])
    (run,) = crawler.OUTPUT.iterdir()
    report = json.loads((run / "papers.json").read_bytes())
    (query,) = report["queries"]
    assert query["invalid"] == 1 and report["errors"]
    if all_bad:
        assert code == 2 and report["status"] == "failed" and report["papers"] == []
    else:
        assert code == 1 and report["status"] == "partial"
        assert (query["received"], query["matched"]) == (3, 2)
        assert {paper[key] for paper in report["papers"]} == expected


def test_partial_failure_keeps_results_without_exception_details(crawler, monkeypatch) -> None:
    get = Mock(side_effect=[metadata("Scania APS failure"), OSError("fixture-private-data")])
    monkeypatch.setattr(crawler.Client, "get", get)
    assert crawler.main(["--topics", "aps"]) == 1
    (run,) = crawler.OUTPUT.iterdir()
    report = json.loads((run / "papers.json").read_bytes())
    assert report["status"] == "partial"
    assert report["papers"][0]["doi"] == "10.1234/example0"
    assert report["errors"] == ["arxiv/aps OSError"]
    assert "fixture-private-data" not in (run / "index.md").read_text(encoding="utf-8")


def test_topic_diversity_and_limit(crawler) -> None:
    records = [
        {"title": "A", "year": 2020, "topics": {"aps": 5}},
        {"title": "B", "year": 2020, "topics": {"aps": 6}},
        {"title": "C", "year": 2020, "topics": {"fleet": 2}},
    ]
    assert [p["title"] for p in crawler.select(records, ["aps", "fleet"], 2)] == ["B", "C"]


def test_incomplete_full_text_does_not_get_published(crawler, monkeypatch) -> None:
    monkeypatch.setattr(crawler.Client, "get", Mock(return_value=b"%PDF-1.7\ntruncated"))
    assert crawler.main(["--reading-list", "aps-boost", "--download"]) == 1
    (run,) = crawler.OUTPUT.iterdir()
    report = json.loads((run / "papers.json").read_bytes())
    assert report["status"] == "partial"
    assert "pdf" not in report["papers"][0]
    assert not list(run.glob("*.pdf"))


def test_no_matches_is_distinct_from_provider_failure(crawler, monkeypatch) -> None:
    monkeypatch.setattr(crawler.Client, "get", Mock(return_value=metadata("Other topic")))
    assert crawler.main(["--topics", "aps", "--sources", "crossref"]) == 2
    (run,) = crawler.OUTPUT.iterdir()
    assert json.loads((run / "papers.json").read_bytes())["status"] == "no_matches"


@pytest.mark.parametrize("url", ["http://arxiv.org/sample", "https://example.invalid/paper"])
def test_unapproved_destinations_are_rejected_before_io(crawler, url: str) -> None:
    with pytest.raises(ValueError, match="Unexpected destination"):
        crawler.Client().get(url)
