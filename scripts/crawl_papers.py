"""Search Crossref and arXiv for maintenance papers using only the Python standard library."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import time
import xml.etree.ElementTree as ET
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timezone
from http.client import HTTPException
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.parse import quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/paper_crawler.json"
OUTPUT = ROOT / "outputs/papers"
HOSTS = {
    "api.crossref.org",
    "export.arxiv.org",
    "arxiv.org",
    "www.arxiv.org",
    "www.mecs-press.org",
    "cdn.aaai.org",
    "www.jmlr.org",
    "jmlr.org",
    "liu.diva-portal.org",
    "repositorio.inesctec.pt",
}
ATOM = "{http://www.w3.org/2005/Atom}"
ARXIV_ID = re.compile(r"(?:\d{4}\.\d{4,5}|[a-z-]+(?:\.[A-Z]{2})?/\d{7})(?:v[1-9]\d*)?")
Record = dict[str, Any]


def clean(value: str) -> str:
    return " ".join(html.unescape(re.sub(r"<[^>]*>", " ", value)).split())


def normalized(value: str) -> str:
    return " ".join(re.findall(r"[^\W_]+", value.casefold()))


def check_url(url: str) -> None:
    parts = urlsplit(url)
    if (
        parts.scheme != "https"
        or parts.hostname not in HOSTS
        or parts.username is not None
        or parts.port not in (None, 443)
    ):
        raise ValueError("Unexpected destination")


class Redirects(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        check_url(newurl)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class Client:
    """Sequential lookups with bounded payloads, one retry and per-provider pacing."""

    def __init__(self) -> None:
        proxy = os.environ.get("PROXY")
        handler = ProxyHandler({"https": proxy}) if proxy else ProxyHandler()
        self.opener = build_opener(handler, Redirects())
        self.next_call: dict[str, float] = {}

    def get(self, url: str, maximum: int = 5 * 1024 * 1024) -> bytes:
        check_url(url)
        host = urlsplit(url).hostname or ""
        provider = "arxiv" if host.endswith("arxiv.org") else host
        for attempt in range(2):
            time.sleep(max(0.0, self.next_call.get(provider, 0.0) - time.monotonic()))
            self.next_call[provider] = time.monotonic() + (3.2 if provider == "arxiv" else 1.1)
            req = Request(
                url, headers={"User-Agent": "SmartMaintenanceResearch/1.0 (literature search)"}
            )
            try:
                with self.opener.open(req, timeout=18) as response:
                    data = response.read(maximum + 1)
                    if response.status != 200 or not data or len(data) > maximum:
                        raise ValueError("Invalid response length or status")
                    return data
            except HTTPError as exc:
                exc.close()
                if attempt or exc.code not in {429, 502, 503, 504}:
                    raise
                delay = exc.headers.get("Retry-After", "4")
                if not delay.isdigit() or int(delay) > 30:
                    raise
                self.next_call[provider] = max(
                    self.next_call[provider], time.monotonic() + int(delay)
                )
        raise RuntimeError("No response")


def _records(
    entries: Iterable[Any],
    parse: Callable[[Any], Record | None],
    invalid: list[int] | None,
    skipped: list[int] | None,
) -> Iterator[Record]:
    """只隔离单条元数据异常，整个响应解码失败仍由查询层处理。"""
    for position, entry in enumerate(entries, 1):
        try:
            record = parse(entry)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError, OverflowError):
            if invalid is None:
                raise
            invalid.append(position)
            continue
        if record is not None:
            yield record
        elif skipped is not None:
            skipped.append(position)


def _crossref_list(item: Record, key: str) -> list[Any]:
    value = item.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"Invalid Crossref {key}")
    return value


def _crossref_item(item: Record) -> Record | None:
    titles = _crossref_list(item, "title")
    venues = _crossref_list(item, "container-title")
    authors = _crossref_list(item, "author")
    issued = item.get("issued")
    if issued is not None and not isinstance(issued, dict):
        raise ValueError("Invalid Crossref issued")
    dates = _crossref_list(issued or {}, "date-parts")
    if dates and not isinstance(dates[0], list):
        raise ValueError("Invalid Crossref date-parts")
    if any(not isinstance(author, dict) for author in authors):
        raise ValueError("Invalid Crossref author")
    title = clean(titles[0]) if titles and titles[0] is not None else ""
    doi = (item.get("DOI") or "").strip().lower()
    if not title or not doi.startswith("10.") or not dates or not dates[0] or not dates[0][0]:
        return None
    return {
        "title": title,
        "year": int(dates[0][0]),
        "authors": [
            clean(a.get("name") or f"{a.get('given', '')} {a.get('family', '')}") for a in authors
        ],
        "venue": clean(venues[0]) if venues and venues[0] is not None else "",
        "doi": doi,
        "abstract": clean(item.get("abstract") or ""),
        "arxiv_id": "",
    }


def crossref(
    data: bytes, *, invalid: list[int] | None = None, skipped: list[int] | None = None
) -> Iterator[Record]:
    entries = json.loads(data)["message"]["items"]
    if not isinstance(entries, list):
        raise ValueError("Invalid Crossref response")
    yield from _records(entries, _crossref_item, invalid, skipped)


def _arxiv_item(entry: ET.Element) -> Record:
    identifier = entry.findtext(ATOM + "id", "").split("/abs/")[-1]
    if not ARXIV_ID.fullmatch(identifier):
        raise ValueError("Invalid arXiv entry")
    return {
        "title": clean(entry.findtext(ATOM + "title", "")),
        "year": int(entry.findtext(ATOM + "published", "")[:4]),
        "authors": [clean(a.text or "") for a in entry.findall(ATOM + "author/" + ATOM + "name")],
        "venue": "arXiv",
        "doi": entry.findtext("{http://arxiv.org/schemas/atom}doi", "").strip().lower(),
        "abstract": clean(entry.findtext(ATOM + "summary", "")),
        "arxiv_id": identifier,
    }


def arxiv(
    data: bytes, *, invalid: list[int] | None = None, skipped: list[int] | None = None
) -> Iterator[Record]:
    if b"<!DOCTYPE" in data.upper():
        raise ValueError("Unexpected document type")
    root = ET.fromstring(data)
    if root.tag != ATOM + "feed":
        raise ValueError("Invalid Atom feed")
    yield from _records(root.findall(ATOM + "entry"), _arxiv_item, invalid, skipped)


def search_url(source: str, query: str, since: int, count: int) -> str:
    if source == "crossref":
        return "https://api.crossref.org/works?" + urlencode(
            {
                "query.title": query,
                "rows": count,
                "filter": f"from-pub-date:{since}-01-01",
            }
        )
    return "https://export.arxiv.org/api/query?" + urlencode(
        {
            "search_query": " AND ".join(f"all:{term}" for term in normalized(query).split()),
            "start": 0,
            "max_results": count,
            "sortBy": "relevance",
        }
    )


def relevance(paper: Record, topic: Record) -> int:
    title = normalized(paper["title"])
    if topic.get("title_any") and not any(normalized(w) in title for w in topic["title_any"]):
        return 0
    if not topic.get("match"):
        words = set(normalized(topic["query"]).split())
        return 1 + len(words.intersection(title.split()))
    body = title + " " + normalized(paper["abstract"])
    score = 0
    for group in topic["match"]:
        terms = [normalized(phrase) for phrase in group if normalized(phrase) in body]
        if not terms:
            return 0
        score += 1 + sum(2 if word in title else 1 for word in terms)
    return score


def arxiv_base(identifier: str) -> str:
    return re.sub(r"v\d+$", "", identifier)


def same_work(existing: Record, item: Record, *, exact_version: bool) -> bool:
    """仅在缺少可比较的稳定标识时使用题名。定向收集需保留指定的版本。"""
    if exact_version:
        return existing["arxiv_id"] == item["arxiv_id"]
    if existing["doi"] and item["doi"]:
        return existing["doi"] == item["doi"]
    if existing["arxiv_id"] and item["arxiv_id"]:
        return arxiv_base(existing["arxiv_id"]) == arxiv_base(item["arxiv_id"])
    return normalized(existing["title"]) == normalized(item["title"])


def _find_match(records: list[Record], item: Record, *, exact_version: bool) -> Record | None:
    """第一阶段只核对稳定标识，避免同名作品抢占后续的精确匹配。"""
    if exact_version:
        return next((r for r in records if same_work(r, item, exact_version=True)), None)
    if item["doi"]:
        published = next((r for r in records if r["doi"] == item["doi"]), None)
        if published is not None:
            return published
    if item["arxiv_id"]:
        base = arxiv_base(item["arxiv_id"])
        for record in records:
            if arxiv_base(record["arxiv_id"]) == base and same_work(
                record, item, exact_version=False
            ):
                return record
    return None


def _combine_matches(target: Record, other: Record) -> None:
    for source in other["sources"]:
        if source not in target["sources"]:
            target["sources"].append(source)
    for topic, score in other["topics"].items():
        target["topics"][topic] = max(score, target["topics"].get(topic, 0))


def _link_preprint(records: list[Record], published: Record, identifier: str) -> None:
    """同一条新元数据同时给出 DOI 和预印本编号时，合并先前分开收录的作品。"""
    base = arxiv_base(identifier)
    matches = [record for record in records if arxiv_base(record["arxiv_id"]) == base]
    if matches:
        # 不覆盖已有的 DOI 归属，不吞并定向收集的版本或有歧义的记录。
        if len(matches) != 1 or matches[0]["doi"] or "selected" in matches[0]["topics"]:
            return
        preprint = matches[0]
        _combine_matches(published, preprint)
        records.remove(preprint)
    published["arxiv_id"] = identifier


def _merge_by_id(records: list[Record], item: Record, topic: str, source: str, score: int) -> None:
    """Prefer published metadata and preserve the preprint link when a work overlaps."""
    record = _find_match(records, item, exact_version=topic == "selected")
    if record is not None:
        if source == "crossref" and "crossref" not in record["sources"]:
            for field in ("title", "year", "venue", "authors", "doi"):
                record[field] = item[field]
        if not record["arxiv_id"] and item["arxiv_id"]:
            if topic != "selected" and item["doi"] and item["doi"] == record["doi"]:
                _link_preprint(records, record, item["arxiv_id"])
            else:
                record["arxiv_id"] = item["arxiv_id"]
        record["doi"] = record["doi"] or item["doi"]
    else:
        record = {k: v for k, v in item.items() if k != "abstract"}
        record.update(topics={}, sources=[])
        records.append(record)
    if source not in record["sources"]:
        record["sources"].append(source)
    record["topics"][topic] = max(score, record["topics"].get(topic, 0))


class _TitlePair(dict[str, Any]):
    """保留两条独立来源供增量合并时还原，来源对象不写入结果字段。"""

    def __init__(self, first: Record, second: Record) -> None:
        super().__init__(second if "crossref" in second["sources"] else first)
        self.parts = (first, second)
        self["doi"] = first["doi"] or second["doi"]
        self["arxiv_id"] = first["arxiv_id"] or second["arxiv_id"]
        self["sources"] = first["sources"].copy()
        self["topics"] = first["topics"].copy()
        _combine_matches(self, second)


def _merge_titles(records: list[Record]) -> list[Record]:
    """第二阶段仅合并唯一的一对同题名、无稳定标识冲突的候选。"""
    positions: dict[str, list[int]] = {}
    for index, record in enumerate(records):
        title = normalized(record["title"])
        if title:
            positions.setdefault(title, []).append(index)
    resolved: list[Record | None] = list(records)
    for group in positions.values():
        if len(group) != 2:
            continue
        i, j = group
        first, second = records[i], records[j]
        if (
            "selected" in first["topics"]
            or "selected" in second["topics"]
            or (first["doi"] and second["doi"])
            or (first["arxiv_id"] and second["arxiv_id"])
        ):
            continue
        resolved[i] = _TitlePair(first, second)
        resolved[j] = None
    return [record for record in resolved if record is not None]


def merge(records: list[Record], item: Record, topic: str, source: str, score: int) -> None:
    """增量调用仍立即返回合并结果。新证据到达时先撤销仅凭题名的匹配。"""
    identified: list[Record] = []
    for record in records:
        if isinstance(record, _TitlePair):
            identified.extend(record.parts)
        else:
            identified.append(record)
    _merge_by_id(identified, item, topic, source, score)
    records[:] = _merge_titles(identified)


def select(records: list[Record], topics: list[str], limit: int) -> list[Record]:
    """Round-robin across topics so one broad query cannot crowd out the rest."""
    groups = {
        name: sorted(
            (p for p in records if name in p["topics"]),
            key=lambda p: (-p["topics"][name], -p["year"], p["title"]),
        )
        for name in topics
    }
    result: list[Record] = []
    while len(result) < limit:
        previous = len(result)
        for papers in groups.values():
            candidate = next((p for p in papers if p not in result), None)
            if candidate and len(result) < limit:
                result.append(candidate)
        if len(result) == previous:
            break
    return result


def publish(run: Path, report: Record) -> None:
    lines = [
        "# 车辆保养研究候选论文",
        "",
        f"检索状态 {report['status']}，共 {len(report['papers'])} 篇。",
        "",
        "自动匹配只表示主题相关性，引用前请核对原文和实验条件。",
        "",
    ]
    for name, topic in report["topics"].items():
        lines.append(f"- {name} · {topic.get('label', '自定义')} · {topic['query']}")
    lines.append("")
    for i, paper in enumerate(report["papers"], 1):
        title = html.escape(paper["title"]).replace("[", "&#91;").replace("]", "&#93;")
        links = []
        if paper["doi"]:
            url = "https://doi.org/" + quote(paper["doi"], safe="/")
            links.append(f"[DOI]({url})")
        if paper["arxiv_id"]:
            links.append(f"[arXiv](https://arxiv.org/abs/{paper['arxiv_id']})")
        if paper.get("pdf_url"):
            links.append(f"[公开原文]({paper['pdf_url']})")
        if paper.get("pdf"):
            links.append(f"[本地 PDF]({paper['pdf']})")
        lines.append(
            f"{i}. {title}（{paper['year']}） · "
            + " / ".join(paper["topics"])
            + " · "
            + " · ".join(links)
        )
    if report["queries"]:
        lines += ["", "## 检索记录", ""]
    for lookup in report["queries"]:
        counts = lookup.get("error") or f"命中 {lookup['matched']} / 返回 {lookup['received']}"
        if lookup.get("skipped"):
            counts += f" / 缺少必需字段跳过 {lookup['skipped']} 条"
        lines.append(f"- {lookup['topic']} · [{lookup['source']}]({lookup['url']}) · {counts}")
    for error in report["errors"]:
        lines.append(f"\n- 检索或下载未完成 · {error}")
    for name, content in (
        ("papers.json", json.dumps(report, indent=2, ensure_ascii=False)),
        ("index.md", "\n".join(lines)),
    ):
        temp = run / (name + ".tmp")
        temp.write_text(content + "\n", encoding="utf-8")
        temp.replace(run / name)


def main(argv: list[str] | None = None) -> int:
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description="按主题收集车辆保养论文，默认仅检索元数据")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--topics", nargs="+", choices=list(config["topics"]))
    mode.add_argument("--query", help="临时检索词，替代预设主题")
    mode.add_argument("--arxiv-ids", nargs="+", help="按 arXiv 编号定向收集已核实的论文")
    mode.add_argument(
        "--reading-list",
        nargs="*",
        metavar="KEY",
        help="精选公开论文，不受起始年份限制。可指定一个或多个编号",
    )
    parser.add_argument(
        "--sources", nargs="+", choices=["crossref", "arxiv"], default=["crossref", "arxiv"]
    )
    parser.add_argument("--since", type=int)
    parser.add_argument("--limit", type=int, default=config["limit"])
    parser.add_argument("--download", action="store_true", help="另存 arXiv 或精选清单的公开 PDF")
    args = parser.parse_args(argv)
    now = datetime.now(timezone.utc)
    if args.since is None:
        args.since = 1991 if args.arxiv_ids else config["since"]
    if args.reading_list:
        unknown = set(args.reading_list) - {item["key"] for item in config["reading_list"]}
        if unknown:
            parser.error(f"未知精选文献编号 {sorted(unknown)}")
    if not 1 <= args.limit <= 100 or not 1900 <= args.since <= now.year:
        parser.error("数量或起始年份超出范围")
    if args.query is not None and not normalized(args.query):
        parser.error("检索词不能为空")
    topics = {k: config["topics"][k] for k in args.topics or config["topics"]}
    if args.query:
        topics = {"custom": {"query": args.query, "match": []}}
    if args.arxiv_ids:
        if len(args.arxiv_ids) > 30 or not all(ARXIV_ID.fullmatch(i) for i in args.arxiv_ids):
            parser.error("请提供不超过 30 个有效 arXiv 编号")
        args.sources = ["arxiv"]
        topics = {"selected": {"label": "按编号补充", "query": ",".join(args.arxiv_ids)}}
    run = OUTPUT / (now.strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:6])
    run.mkdir(parents=True)
    client = Client()
    records: list[Record] = []
    report: Record = {
        "timestamp": now.isoformat(),
        "topics": topics,
        "since": args.since,
        "limit": args.limit,
        "queries": [],
        "errors": [],
        "papers": [],
    }
    print(f"Output: {run}", flush=True)
    if args.reading_list is not None:
        report["topics"] = {"reading": {"label": "精选", "query": "预先核对的开放原文"}}
        report["since"] = None
        topics = {}
        for item in config["reading_list"]:
            if args.reading_list and item["key"] not in args.reading_list:
                continue
            check_url(item["pdf_url"])
            if not re.fullmatch(r"[a-z0-9-]+", item["key"]):
                parser.error("精选文献标识无效")
            records.append(
                {
                    "arxiv_id": "",
                    "doi": "",
                    **item,
                    "topics": {"reading": 1},
                    "sources": ["curated"],
                }
            )
    for name, topic in topics.items():
        for source in dict.fromkeys(args.sources):
            if args.arxiv_ids:
                url = "https://export.arxiv.org/api/query?" + urlencode(
                    {
                        "id_list": topic["query"],
                        "max_results": len(args.arxiv_ids),
                    }
                )
            else:
                url = search_url(source, topic["query"], args.since, config["per_query"])
            info: Record = {"topic": name, "source": source, "url": url}
            report["queries"].append(info)
            try:
                parse = crossref if source == "crossref" else arxiv
                invalid: list[int] = []
                skipped: list[int] = []
                found = list(parse(client.get(url), invalid=invalid, skipped=skipped))
                info.update(received=len(found) + len(invalid) + len(skipped), skipped=len(skipped))
                if invalid:
                    info["invalid"] = len(invalid)
                    if not found:
                        raise ValueError("No valid metadata")
                    report["errors"].append(f"{source}/{name} 跳过 {len(invalid)} 条异常记录")
                hits = 0
                for item in found:
                    if args.arxiv_ids and not (
                        item["arxiv_id"] in args.arxiv_ids
                        or arxiv_base(item["arxiv_id"]) in args.arxiv_ids
                    ):
                        continue
                    score = relevance(item, topic)
                    if score and args.since <= item["year"] <= now.year and item["title"]:
                        _merge_by_id(records, item, name, source, score)
                        hits += 1
                info["matched"] = hits
                print(f"{source}/{name}: {hits}/{info['received']}", flush=True)
            except (
                OSError,
                HTTPException,
                AttributeError,
                ValueError,
                KeyError,
                IndexError,
                TypeError,
                ET.ParseError,
            ) as exc:
                reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
                info["error"] = reason
                report["errors"].append(f"{source}/{name} {reason}")
                print(report["errors"][-1], flush=True)
    if args.reading_list is None and not args.arxiv_ids:
        records = [dict(record) for record in _merge_titles(records)]
    report["unique_matches"] = len(records)
    report["papers"] = select(records, list(report["topics"]), args.limit)
    has_response = any("matched" in q for q in report["queries"])
    if args.arxiv_ids and has_response:
        # 定向请求以最终交付的版本为准，查询匹配后仍可能被输出上限截掉。
        returned = {p["arxiv_id"] for p in report["papers"]}
        returned.update(arxiv_base(p["arxiv_id"]) for p in report["papers"])
        for identifier in dict.fromkeys(args.arxiv_ids):
            if identifier not in returned:
                report["errors"].append(f"未收录 {identifier}，请检查年份、编号或输出上限")
    if args.reading_list is not None and len(report["papers"]) < len(records):
        published = {p["key"] for p in report["papers"]}
        for record in records:
            if record["key"] not in published:
                report["errors"].append(f"未收录 {record['key']}，请检查输出上限")
    for item in report["papers"]:
        identifier = item["arxiv_id"] or item.get("key", "")
        print(item["year"], item["title"], item["doi"] or identifier, flush=True)
        if args.download and identifier:
            try:
                url = item.get("pdf_url") or f"https://arxiv.org/pdf/{identifier}"
                pdf = client.get(url, 25 * 1024 * 1024)
                if not pdf.startswith(b"%PDF-") or b"%%EOF" not in pdf[-2048:]:
                    raise ValueError("Not a complete PDF")
                filename = identifier.replace("/", "_") + ".pdf"
                temporary = run / (filename + ".tmp")
                temporary.write_bytes(pdf)
                temporary.replace(run / filename)
                item.update(pdf=filename, sha256=hashlib.sha256(pdf).hexdigest())
            except (OSError, HTTPException, ValueError) as exc:
                reason = f"HTTP {exc.code}" if isinstance(exc, HTTPError) else type(exc).__name__
                if isinstance(exc, ValueError) and str(exc) in {
                    "Unexpected destination",
                    "Invalid response length or status",
                    "Not a complete PDF",
                }:
                    reason = str(exc)
                report["errors"].append(f"{identifier} {reason}")
                print(report["errors"][-1], flush=True)
    report["status"] = "partial" if report["errors"] else "complete"
    if not report["papers"]:
        report["status"] = "no_matches" if has_response else "failed"
    publish(run, report)
    print(f"{report['status']}: {run / 'index.md'}")
    return 2 if not report["papers"] else int(bool(report["errors"]))


if __name__ == "__main__":
    raise SystemExit(main())
