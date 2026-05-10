"""
读取 result（或给定路径）下的抓取结果 CSV，按「发表日期」聚合篇数并绘制直方图（柱状）。
日期列名为 published，格式与 fetch_paper 导出一致。
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Literal

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd


class _Fmt(
    argparse.ArgumentDefaultsHelpFormatter, argparse.RawDescriptionHelpFormatter
):
    pass


def resolve_csv_path(raw: str, *, result_dir: Path) -> Path:
    raw = raw.strip().strip("\"'")
    p = Path(raw).expanduser()
    if p.is_dir():
        print("参数应为 CSV 文件路径，不是目录。", file=sys.stderr)
        sys.exit(1)
    if p.is_file():
        return p.resolve()
    candidate = result_dir / p.name
    if candidate.is_file():
        return candidate.resolve()
    print(f"找不到 CSV：{p}；在 {candidate} 下也未找到。", file=sys.stderr)
    sys.exit(1)


AggBucket = Literal["day", "month", "year"]


def counts_by_bucket(series: pd.Series, bucket: AggBucket) -> pd.Series:
    ts = pd.to_datetime(series.dropna(), errors="coerce").dropna()
    if getattr(ts.dt, "tz", None) is not None:
        ts = ts.dt.tz_convert(None)

    dt_index = pd.DatetimeIndex(pd.to_datetime(ts, utc=False).values)
    if bucket == "day":
        keys = dt_index.normalize()
    elif bucket == "month":
        keys = pd.to_datetime(dt_index.strftime("%Y-%m-01"))
    else:
        keys = pd.to_datetime(dt_index.strftime("%Y-01-01"))

    grouped = pd.Series(1.0, index=keys).groupby(keys).sum()
    return grouped.sort_index().astype(int)


def bar_width_for_bucket(bucket: AggBucket, n_bars: int) -> float:
    if bucket == "day":
        return 0.85
    if bucket == "month":
        return 22 if n_bars <= 48 else max(600 / max(n_bars, 1), 8)
    return 260 if n_bars <= 5 else max(3000 / max(n_bars, 1), 120)


def render_histogram(
    csv_path: Path,
    *,
    bucket: AggBucket = "day",
    output_path: Path | None = None,
    figsize: tuple[float, float] = (11.0, 5.0),
) -> Path:
    """
    读取 CSV（须含 published 列），按 bucket 聚合并保存 PNG。
    返回写入的图片路径。
    """
    csv_path = csv_path.expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(csv_path)

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    if "published" not in df.columns:
        raise ValueError('CSV must contain a "published" column')

    timestamps = pd.to_datetime(
        df["published"].astype(str).str.strip().replace({"": pd.NA, "nan": pd.NA}),
        errors="coerce",
    )
    valid = timestamps.dropna()
    if valid.empty:
        raise ValueError("No parseable dates in published column")

    skipped = len(timestamps) - len(valid)
    if skipped:
        print(f"Note: skipped {skipped} rows with invalid published.", file=sys.stderr)

    counts = counts_by_bucket(timestamps, bucket)

    suffix = {"day": "_daily", "month": "_monthly", "year": "_yearly"}[bucket]
    out_path = output_path
    if out_path is None:
        out_path = csv_path.with_name(csv_path.stem + suffix + "_histogram.png")
    else:
        out_path = out_path.expanduser().resolve()

    fig, ax = plt.subplots(figsize=tuple(figsize))
    w = bar_width_for_bucket(bucket, len(counts))
    ax.bar(
        counts.index,
        counts.values,
        width=w,
        align="center",
        edgecolor="black",
        linewidth=0.3,
    )
    agg_label_en = {"day": "day", "month": "month", "year": "year"}[bucket]
    agg_title_en = {"day": "Daily", "month": "Monthly", "year": "Annual"}[bucket]

    ax.set_xlabel(f"Publication {agg_label_en}")
    ax.set_ylabel("Number of articles")
    ax.set_title(
        f"{agg_title_en} article count — {csv_path.name} "
        f"({int(counts.sum())} rows with valid dates; by {bucket})"
    )

    if bucket == "year":
        ax.xaxis.set_major_locator(mdates.YearLocator())
        fmt = mdates.DateFormatter("%Y")
    elif bucket == "month":
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        fmt = mdates.DateFormatter("%Y-%m")
    else:
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        fmt = mdates.DateFormatter("%Y-%m-%d")

    ax.xaxis.set_major_formatter(fmt)
    plt.setp(ax.get_xticklabels(), rotation=25, ha="right")
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

    return out_path


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="读取抓取结果 CSV，按 published 列的日期生成文章数量直方图。\n\n"
        "若只写文件名且在 result/ 中存在同名文件，会自动从 result/ 读取。",
        formatter_class=_Fmt,
        epilog="示例:\n"
        '  python plot_result_histogram.py 2026-05-11_KL.csv\n'
        '  python plot_result_histogram.py result/2026-05-11_KL.csv -m\n'
        '  python plot_result_histogram.py result/2026-05-11_KL.csv --year -o KL_hist.png\n',
    )
    p.add_argument(
        "csv_file",
        help="CSV 路径或文件名（若在 result 下存在同名文件会自动解析）",
    )
    p.add_argument(
        "--result-dir",
        type=Path,
        default=Path("result"),
        help='当 csv_file 仅为文件名而未找到时，在此目录查找（默认 "result"）',
    )
    p.add_argument(
        "-o",
        "--output",
        type=Path,
        default=None,
        help="输出图片路径；默认写入与 CSV 同目录，文件名为「原名_histogram.png」",
    )
    b = p.add_mutually_exclusive_group()
    b.add_argument(
        "-d",
        "--day",
        dest="bucket",
        action="store_const",
        const="day",
        help="按自然日聚合（默认；未指定 -m/-y 时使用）",
    )
    b.add_argument(
        "-m",
        "--month",
        dest="bucket",
        action="store_const",
        const="month",
        help="按月聚合",
    )
    b.add_argument(
        "-y",
        "--year",
        dest="bucket",
        action="store_const",
        const="year",
        help="按自然年聚合",
    )
    p.set_defaults(bucket="day")
    p.add_argument(
        "--figsize",
        type=float,
        nargs=2,
        metavar=("W", "H"),
        default=(11.0, 5.0),
        help="图像尺寸（英寸）",
    )
    return p


def main() -> None:
    args = build_parser().parse_args()

    csv_path = resolve_csv_path(args.csv_file, result_dir=args.result_dir)
    bucket: AggBucket = args.bucket  # type: ignore[assignment]
    try:
        out_path = render_histogram(
            csv_path,
            bucket=bucket,
            output_path=args.output,
            figsize=tuple(args.figsize),
        )
    except (FileNotFoundError, ValueError) as e:
        print(e, file=sys.stderr)
        sys.exit(1)

    print(f"已写入: {out_path}")


if __name__ == "__main__":
    main()
