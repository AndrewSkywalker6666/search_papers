"""
从 arXiv 与 Google Scholar 收集文献，按用户提供的正则匹配标题与摘要，并导出 CSV。
默认仅检索 arXiv、仅保留「投稿/发布日在最近一年内」的记录；Google Scholar 需显式开启。
"""

from __future__ import annotations

import argparse
import re
import sys
import time
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

try:
    import arxiv
except ImportError:
    arxiv = None  # type: ignore

try:
    from scholarly import scholarly
except ImportError:
    scholarly = None  # type: ignore

try:
    from plot_result_histogram import render_histogram
except ImportError:
    render_histogram = None  # type: ignore


class _HelpFormatter(
    argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter
):
    """默认参数说明 + description/epilog 保留换行。"""


def pattern_to_arxiv_query(pattern: str) -> str:
    """从正则中提取若干词项，拼成 arXiv 可接受的 OR 查询（缩小候选集）。"""
    words = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,}", pattern)
    if not words:
        return "cat:cs.*"
    seen: list[str] = []
    for w in words:
        if w not in seen:
            seen.append(w)
        if len(seen) >= 6:
            break
    return " OR ".join(f"all:{w}" for w in seen)


def pattern_to_scholar_query(pattern: str) -> str:
    """Google Scholar 免费文本检索用空格连接词项。"""
    words = re.findall(r"[A-Za-z0-9\u4e00-\u9fff]{2,}", pattern)
    if not words:
        return "machine learning"
    return " ".join(words[:8])


def safe_filename_part(text: str, max_len: int = 80) -> str:
    s = re.sub(r'[<>:"/\\|?*\n\r\t]', "_", text.strip())
    s = s[:max_len] if len(s) > max_len else s
    return s or "keyword"


def matches_pattern(
    pattern: str, title: str, abstract: str, *, title_only: bool = False
) -> bool:
    hay = title.replace("\n", " ") if title_only else f"{title}\n{abstract or ''}"
    try:
        return re.search(pattern, hay, re.DOTALL | re.IGNORECASE) is not None
    except re.error as e:
        raise SystemExit(f"正则表达式无效: {e}") from e


def _as_naive_utc(dt: datetime) -> datetime:
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt


def coerced_pub_date(published_dt: datetime | None) -> date | None:
    if published_dt is None:
        return None
    return _as_naive_utc(published_dt).date()


def published_on_or_after(published_dt: datetime | None, cutoff: date) -> bool:
    d = coerced_pub_date(published_dt)
    if d is None:
        return False
    return d >= cutoff


def _parse_optional_date(val: Any) -> date | None:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val.date()
    if isinstance(val, date):
        return val
    if isinstance(val, str):
        s = val.strip()[:40]
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%b %d, %Y", "%B %d, %Y", "%Y-%m", "%Y"):
            try:
                return datetime.strptime(s, fmt).date()
            except ValueError:
                continue
    return None


def scholar_in_recent_year(bib: dict[str, Any], window_start: date, window_end: date) -> bool:
    """判断 Scholar 条目发布时间是否可能落在「最近一年」滑动窗口内。仅年份时用自然年与窗口求交集。"""
    for key in ("pub_date", "publication_date"):
        d = _parse_optional_date(bib.get(key))
        if d is None:
            continue
        return window_start <= d <= window_end
    py = bib.get("pub_year")
    if py is not None:
        try:
            y = int(py)
        except (TypeError, ValueError):
            pass
        else:
            span_start = date(y, 1, 1)
            span_end = date(y, 12, 31)
            return span_end >= window_start and span_start <= window_end
    return False


def fetch_arxiv(
    pattern: str,
    max_results: int,
    window_start: date,
    window_end: date,
    title_only: bool,
    *,
    delay_seconds: float,
    http_retries: int,
    rounds_on_429: int = 6,
) -> list[dict[str, Any]]:
    if arxiv is None:
        print("未安装 arxiv 包，跳过 arXiv（pip install arxiv）", file=sys.stderr)
        return []
    rounds_on_429 = max(1, rounds_on_429)
    query = pattern_to_arxiv_query(pattern)
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.SubmittedDate,
    )

    def run_once() -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        client = arxiv.Client(
            page_size=100,
            delay_seconds=delay_seconds,
            num_retries=http_retries,
        )
        for r in client.results(search):
            if not published_on_or_after(r.published, window_start):
                if r.published is not None:
                    break
                continue
            pd = coerced_pub_date(r.published)
            if pd is not None and pd > window_end:
                continue
            title = (r.title or "").replace("\n", " ")
            abstract = (r.summary or "").replace("\n", " ")
            if not matches_pattern(pattern, title, abstract, title_only=title_only):
                continue
            authors = ", ".join(a.name for a in (r.authors or []))
            rows.append(
                {
                    "source": "arXiv",
                    "title": title,
                    "abstract": abstract,
                    "authors": authors,
                    "published": str(pd) if pd is not None else "",
                    "url": r.entry_id or r.pdf_url or "",
                }
            )
        return rows

    for attempt in range(rounds_on_429):
        try:
            return run_once()
        except arxiv.HTTPError as e:
            if e.status == 429 and attempt + 1 < rounds_on_429:
                wait = min(120.0, 25.0 * (attempt + 1))
                print(
                    f"arXiv 返回 HTTP 429（请求过频被限流），等待 {wait:.0f} 秒后从头重试 "
                    f"（{attempt + 2}/{rounds_on_429}）…",
                    file=sys.stderr,
                )
                time.sleep(wait)
                continue
            print(
                "arXiv API 请求失败：若非限流，请检查网络；若是 429，可增大 "
                "--arxiv-delay（建议 ≥3 秒）或减少短时间内的多次抓取。",
                file=sys.stderr,
            )
            raise


def fetch_scholar(
    pattern: str,
    max_results: int,
    window_start: date,
    window_end: date,
    title_only: bool,
) -> list[dict[str, Any]]:
    if scholarly is None:
        print("未安装 scholarly 包，跳过 Google Scholar（pip install scholarly）", file=sys.stderr)
        return []
    q = pattern_to_scholar_query(pattern)
    rows: list[dict[str, Any]] = []
    try:
        it: Iterator[dict[str, Any]] = scholarly.search_pubs(q)
    except Exception as e:
        print(f"Google Scholar 检索初始化失败（可能被限流或网络问题）: {e}", file=sys.stderr)
        return []
    taken = 0
    scanned = 0
    scan_limit = max(max_results * 15, max_results + 20)
    while taken < max_results and scanned < scan_limit:
        try:
            pub = next(it)
        except StopIteration:
            break
        except Exception as e:
            print(f"Google Scholar 单条获取失败: {e}", file=sys.stderr)
            break
        scanned += 1
        bib = pub.get("bib") or {}
        if not scholar_in_recent_year(bib, window_start, window_end):
            continue
        title = (bib.get("title") or "").replace("\n", " ")
        abstract = (bib.get("abstract") or "").replace("\n", " ")
        if not matches_pattern(pattern, title, abstract, title_only=title_only):
            continue
        authors = bib.get("author")
        if isinstance(authors, list):
            authors_str = ", ".join(authors)
        else:
            authors_str = str(authors or "")
        url = pub.get("pub_url") or pub.get("eprint_url") or ""
        pub_year = bib.get("pub_year", "")
        rows.append(
            {
                "source": "Google Scholar",
                "title": title,
                "abstract": abstract,
                "authors": authors_str,
                "published": str(pub_year) if pub_year is not None else "",
                "url": url,
            }
        )
        taken += 1
    return rows


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="从 arXiv（默认）与可选 Google Scholar 抓取文献，用正则匹配；"
        "仅保留「最近一年内」发表（滑动 365 天窗口），导出 CSV 到 result/。\n\n"
        "使用方法请使用内置帮助选项： python fetch_paper.py -h  （与 --help 相同）",
        formatter_class=_HelpFormatter,
        epilog=(
            "示例:\n"
            '  python fetch_paper.py -p "transformer|attention"\n'
            '  python fetch_paper.py -p "BERT" --title-only\n'
            '  python fetch_paper.py -p "graph\\\\s+neural" --scholar --arxiv-max 200\n'
            "\n选项 -h、--help 由 argparse 提供，与其它参数一起在帮助中列出。"
        ),
    )
    p.add_argument(
        "-p",
        "--pattern",
        required=True,
        help="正则表达式（默认在「标题 + 摘要」中匹配）；若指定 --title-only 则仅在标题内匹配",
    )
    p.add_argument(
        "--title-only",
        action="store_true",
        help="仅在题目（标题）中匹配正则；不检索摘要正文",
    )
    p.add_argument(
        "--arxiv-max",
        type=int,
        default=500,
        help="arXiv 侧最多拉取的候选条数（越大越慢，默认 500）",
    )
    p.add_argument(
        "--arxiv-delay",
        type=float,
        default=0.05,
        help="两次 arXiv API 请求之间的最短间隔（秒）；官方建议不少于 3 秒（默认 0.05）",
    )
    p.add_argument(
        "--arxiv-http-retries",
        type=int,
        default=8,
        help="单次请求失败时库内重试次数（默认 8）",
    )
    p.add_argument(
        "--scholar-max",
        type=int,
        default=30,
        help="Google Scholar 侧最多保留的匹配条数（默认 30；Scholar 易限流，不宜过大）",
    )
    p.add_argument(
        "--no-arxiv",
        action="store_true",
        help="不检索 arXiv",
    )
    p.add_argument(
        "--scholar",
        action="store_true",
        help="启用 Google Scholar（默认关闭）",
    )
    p.add_argument(
        "-o",
        "--output-dir",
        type=Path,
        default=None,
        help='CSV 输出目录；默认「result」+ 当日日期（YYYYMMDD），例如 result20260511',
    )
    p.add_argument(
        "--no-histogram",
        action="store_true",
        help="保存 CSV 后不自动生成按日（-d）直方图",
    )
    return p


def main() -> None:
    args = build_arg_parser().parse_args()
    pattern: str = args.pattern
    # 预检正则
    matches_pattern(pattern, "", "", title_only=args.title_only)

    window_end = date.today()
    window_start = window_end - timedelta(days=365)

    all_rows: list[dict[str, Any]] = []
    if not args.no_arxiv:
        print("正在检索 arXiv（最近一年）…")
        all_rows.extend(
            fetch_arxiv(
                pattern,
                args.arxiv_max,
                window_start,
                window_end,
                args.title_only,
                delay_seconds=max(3.0, args.arxiv_delay),
                http_retries=max(1, args.arxiv_http_retries),
            )
        )
    if args.scholar:
        print("正在检索 Google Scholar（可能较慢或失败）…")
        all_rows.extend(
            fetch_scholar(
                pattern,
                args.scholar_max,
                window_start,
                window_end,
                args.title_only,
            )
        )

    if not all_rows:
        print(
            "未找到匹配项。可尝试放宽正则、增大 --arxiv-max，"
            "或检查关键词是否在最近一年内确有论文。"
        )
        sys.exit(1)

    df = pd.DataFrame(all_rows)
    df = df.drop_duplicates(subset=["title", "url"], keep="first")

    today_str = window_end.isoformat()
    fname = f"{today_str}_{safe_filename_part(pattern)}.csv"
    out_dir = args.output_dir
    if out_dir is None:
        out_dir = Path(f"result{window_end.strftime('%Y%m%d')}")
    out_path = out_dir.expanduser().resolve() / fname
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"已写入: {out_path}（共 {len(df)} 条；窗口 {window_start}～{window_end}）")

    if not args.no_histogram:
        if render_histogram is None:
            print(
                "无法导入 plot_result_histogram（或缺少依赖），已跳过按日直方图。",
                file=sys.stderr,
            )
        else:
            try:
                png_path = render_histogram(out_path, bucket="day")
                print(f"已生成按日直方图: {png_path}")
            except Exception as e:
                print(f"按日直方图生成失败（CSV 已保存）: {e}", file=sys.stderr)


if __name__ == "__main__":
    main()
