"""使用临时目录、合成元数据和替身传输，覆盖论文检索入口。"""

import importlib
import json
from itertools import permutations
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
    report = json.loads((run / "papers.json").read_bytes())
    (query,) = report["queries"]
    assert (query["received"], query["skipped"], query["matched"]) == (3, 1, 2)
    assert report["status"] == "complete" and not report["errors"]
    papers = report["papers"]
    assert {paper["doi"] for paper in papers} == {"10.1234/example0", "10.1234/example1"}


def test_crossref_distinguishes_missing_fields_from_invalid_containers(crawler, monkeypatch) -> None:
    data = json.loads(metadata("Scania APS failure"))
    items = data["message"]["items"]
    good = items[0]
    # 两条缺项、六条类型错误、一条有效。错误条目不得被截取为单字标题或期刊名。
    for index, fields in enumerate(
        [
            {"title": []},
            {"issued": {"date-parts": [[]]}},
            {"title": "Scania APS failure"},
            {"container-title": "Example Journal"},
            {"author": {"name": "A"}},
            {"author": ["A"]},
            {"issued": []},
            {"issued": {"date-parts": ["2021"]}},
        ]
    ):
        items.append({**good, "DOI": f"10.1234/bad{index}", **fields})
    monkeypatch.setattr(crawler.Client, "get", Mock(return_value=json.dumps(data).encode()))
    assert crawler.main(["--topics", "aps", "--sources", "crossref"]) == 1
    (run,) = crawler.OUTPUT.iterdir()
    report = json.loads((run / "papers.json").read_bytes())
    (query,) = report["queries"]
    assert (query["received"], query["skipped"], query["invalid"], query["matched"]) == (9, 2, 6, 1)
    assert report["status"] == "partial" and report["errors"]
    assert [p["doi"] for p in report["papers"]] == ["10.1234/example0"]
    assert "缺少必需字段跳过 2 条" in (run / "index.md").read_text(encoding="utf-8")


def _paper(title: str, doi: str = "", arxiv_id: str = "") -> dict:
    return {
        "title": title,
        "doi": doi,
        "arxiv_id": arxiv_id,
        "authors": [],
        "venue": "Journal" if doi else "arXiv",
        "year": 2021,
    }


@pytest.mark.parametrize("identity", ["doi", "arxiv"])
def test_stable_identity_beats_earlier_title_match(crawler, identity: str) -> None:
    # 新版本与第一个候选同名，稳定标识只指向第二个候选。
    papers = []
    if identity == "doi":
        first = _paper("Same title", arxiv_id="2101.00001v1")
        second = _paper("Earlier title", doi="10.1234/b")
        incoming = _paper("Same title", doi="10.1234/b")
    else:
        first = _paper("Same title", doi="10.1234/a")
        second = _paper("Earlier title", arxiv_id="2101.00002v1")
        incoming = _paper("Same title", arxiv_id="2101.00002v2")
    for item in (first, second):
        source = "crossref" if item["doi"] else "arxiv"
        crawler.merge(papers, item, "aps", source, 1)
    crawler.merge(papers, incoming, "missing", "crossref" if identity == "doi" else "arxiv", 3)
    assert len(papers) == 2
    by_topic = [p for p in papers if "missing" in p["topics"]]
    (matched,) = by_topic
    assert matched["doi"] == second["doi"]
    if identity == "doi":
        assert matched["arxiv_id"] == ""
    else:
        assert matched["arxiv_id"].startswith("2101.00002v")
    assert matched["topics"] == {"aps": 1, "missing": 3}


@pytest.mark.parametrize("order", list(permutations(range(3))))
def test_later_identifier_undoes_tentative_title_match(crawler, order) -> None:
    # DOI a 只属于第二条预印本。同名的第一条预印本不能继承出版方信息或主题分。
    records = [
        (_paper("Same title", doi="10.1234/a"), "aps", "crossref", 3),
        (_paper("Same title", arxiv_id="2101.00001v1"), "missing", "arxiv", 5),
        (_paper("Same title", doi="10.1234/a", arxiv_id="2101.00002v1"), "cost", "arxiv", 7),
    ]
    papers = []
    for index in order:
        crawler.merge(papers, *records[index])
    assert len(papers) == 2
    by_id = {p["arxiv_id"]: p for p in papers}
    unrelated = by_id["2101.00001v1"]
    assert unrelated["doi"] == "" and unrelated["sources"] == ["arxiv"]
    assert unrelated["topics"] == {"missing": 5}
    published = by_id["2101.00002v1"]
    assert published["doi"] == "10.1234/a" and published["venue"] == "Journal"
    assert sorted(published["sources"]) == ["arxiv", "crossref"]
    assert published["topics"] == {"aps": 3, "cost": 7}


def test_second_publication_invalidates_previously_unique_title(crawler) -> None:
    papers = []
    crawler.merge(papers, _paper("Same title", doi="10.1234/a"), "aps", "crossref", 3)
    crawler.merge(papers, _paper("Same title", arxiv_id="2101.00001v1"), "cost", "arxiv", 5)
    (pair,) = papers
    assert pair["doi"] == "10.1234/a" and pair["arxiv_id"] == "2101.00001v1"
    # 新增同题名的第二个 DOI 后，原先唯一的题名配对应解除且各自主题应恢复。
    crawler.merge(papers, _paper("Same title", doi="10.1234/b"), "missing", "crossref", 7)
    assert {(p["doi"], p["arxiv_id"]): p["topics"] for p in papers} == {
        ("10.1234/a", ""): {"aps": 3},
        ("10.1234/b", ""): {"missing": 7},
        ("", "2101.00001v1"): {"cost": 5},
    }


def test_selected_version_is_never_paired_by_title(crawler) -> None:
    papers = []
    crawler.merge(papers, _paper("Same title", doi="10.1234/a"), "aps", "crossref", 3)
    crawler.merge(papers, _paper("Same title", arxiv_id="2101.00001v1"), "selected", "arxiv", 1)
    assert {(p["doi"], p["arxiv_id"]) for p in papers} == {
        ("10.1234/a", ""),
        ("", "2101.00001v1"),
    }


@pytest.mark.parametrize("sources", [("crossref", "arxiv"), ("arxiv", "crossref")])
def test_cli_resolves_ids_before_titles_without_exporting_internal_fields(
    crawler, monkeypatch, sources
) -> None:
    shared, unique = "Scania APS failure comparison", "Scania APS failure estimation"
    # 先到的同名预印本没有 DOI，后一条有确切 DOI。另一篇仍应按唯一标题合并。
    items = [
        ("2101.00001v1", shared, ""),
        ("2101.00002v1", shared, "<ax:doi>10.1234/example0</ax:doi>"),
        ("2101.00003v1", unique, ""),
    ]
    entries = "".join(
        f"<entry><id>https://arxiv.org/abs/{identifier}</id><title>{title}</title>"
        f"<published>2020-01-01T00:00:00Z</published>{doi}</entry>"
        for identifier, title, doi in items
    )
    feed = (
        '<feed xmlns="http://www.w3.org/2005/Atom" xmlns:ax="http://arxiv.org/schemas/atom">'
        f"{entries}</feed>"
    ).encode()
    responses = {"api.crossref.org": metadata(shared, unique), "export.arxiv.org": feed}
    monkeypatch.setattr(crawler.Client, "get", lambda self, url: responses[urlsplit(url).hostname])
    assert crawler.main(["--topics", "aps", "--sources", *sources]) == 0
    (run,) = crawler.OUTPUT.iterdir()
    report = json.loads((run / "papers.json").read_bytes())
    assert report["unique_matches"] == len(report["papers"]) == 3
    assert {(p["arxiv_id"], p["doi"], p["year"]) for p in report["papers"]} == {
        ("2101.00001v1", "", 2020),
        ("2101.00002v1", "10.1234/example0", 2021),
        ("2101.00003v1", "10.1234/example1", 2021),
    }
    public_fields = {"title", "year", "authors", "venue", "doi", "arxiv_id", "topics", "sources"}
    for paper in report["papers"]:
        assert set(paper) == public_fields
        assert set(paper["sources"]) == ({"arxiv", "crossref"} if paper["doi"] else {"arxiv"})


@pytest.mark.parametrize("published_first", [False, True])
def test_dual_identifier_joins_preprint_and_publication(crawler, published_first: bool) -> None:
    papers = []
    preprint = _paper("Initial draft", arxiv_id="2101.00001v1")
    publication = _paper("Published article", doi="10.1234/a")
    publication.update(authors=["Author"], year=2022)
    items = [(preprint, "arxiv", 7), (publication, "crossref", 3)]
    if published_first:
        items.reverse()
    for item, source, score in items:
        crawler.merge(papers, item, "aps", source, score)
    crawler.merge(papers, preprint, "missing", "arxiv", 2)
    crawler.merge(papers, publication, "cost", "crossref", 6)
    assert len(papers) == 2
    # 两篇题名不同，只有后续条目的两个稳定标识能确认同一作品。
    link = _paper("Updated draft", doi="10.1234/a", arxiv_id="2101.00001v2")
    crawler.merge(papers, link, "aps", "arxiv", 4)
    crawler.merge(papers, link, "cost", "arxiv", 5)
    (merged,) = papers
    assert merged["doi"] == "10.1234/a" and merged["arxiv_id"] == "2101.00001v2"
    assert merged["title"] == "Published article" and merged["venue"] == "Journal"
    assert merged["year"] == 2022 and merged["authors"] == ["Author"]
    assert sorted(merged["sources"]) == ["arxiv", "crossref"]
    assert merged["topics"] == {"aps": 7, "missing": 2, "cost": 6}


@pytest.mark.parametrize("protected", ["conflicting_doi", "exact_version"])
def test_link_preserves_conflicting_doi_and_selected_version(crawler, protected: str) -> None:
    papers = []
    doi = "10.1234/b" if protected == "conflicting_doi" else ""
    topic = "selected" if protected == "exact_version" else "aps"
    preprint = _paper("Draft", doi=doi, arxiv_id="2101.00001v1")
    crawler.merge(papers, preprint, topic, "arxiv", 2)
    crawler.merge(papers, _paper("Article", doi="10.1234/a"), "aps", "crossref", 3)
    link = _paper("Updated draft", doi="10.1234/a", arxiv_id="2101.00001v2")
    crawler.merge(papers, link, "cost", "arxiv", 4)
    assert {(p["doi"], p["arxiv_id"]) for p in papers} == {
        (doi, "2101.00001v1"),
        ("10.1234/a", ""),
    }
    (original,) = [p for p in papers if p["arxiv_id"] == "2101.00001v1"]
    assert original["topics"] == {topic: 2}


@pytest.mark.parametrize("ambiguous", [False, True])
def test_title_fallback_requires_one_unambiguous_match(crawler, ambiguous: bool) -> None:
    papers = []
    crawler.merge(papers, _paper("Same title", doi="10.1234/a"), "aps", "crossref", 1)
    if ambiguous:
        crawler.merge(papers, _paper("Same title", doi="10.1234/b"), "aps", "crossref", 1)
    crawler.merge(papers, _paper("Same Title", arxiv_id="2101.00001v1"), "cost", "arxiv", 2)
    links = {(p["doi"], p["arxiv_id"]) for p in papers}
    if ambiguous:
        assert links == {("10.1234/a", ""), ("10.1234/b", ""), ("", "2101.00001v1")}
    else:
        assert links == {("10.1234/a", "2101.00001v1")}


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
