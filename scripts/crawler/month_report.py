"""Read-only throughput audit of three published monthly Edge collections."""
import argparse
import csv
import json
import re
import sqlite3
from collections import Counter
from contextlib import closing
from datetime import datetime, timedelta
from pathlib import Path

from collect import CST, spreadsheet_row
from month_store import FIELDS

ACCOUNTS = ("34_央视新闻", "37_中国青年报", "17_湖北日报")
MONTH = re.compile(r"20\d\d-(0[1-9]|1[0-2])")


def readonly(path):
    return closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True))


def published(path, identity):
    """Verify the CSV against one SQLite snapshot before accepting this month."""
    with readonly(path) as db:
        db.execute("BEGIN")
        if db.execute("SELECT profile,name,handle,month FROM source").fetchall() != [(*identity, path.stem)]:
            raise ValueError("月度账号或月份不符")
        videos, excluded = {}, 0
        for vid, kind, raw in db.execute("SELECT id,kind,payload FROM cards"):
            if kind in ("album", "article") and raw is None:
                excluded += 1
                continue
            if kind != "video" or not raw:
                raise ValueError("无法核对作品类型")
            row = json.loads(raw)
            if (row["account"], row["source_url"], row["video_id"], row["group_month"]) != (
                    identity[1], identity[0], vid, path.stem):
                raise ValueError("作品与月度库身份不匹配")
            videos[vid] = row
    with path.with_suffix(".csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != FIELDS:
            raise ValueError("月表列不一致")
        pending = set(videos)
        for item in reader:
            vid = item["video_id"]
            if vid not in pending or item != spreadsheet_row(
                    {k:v for k,v in videos[vid].items() if k!="first_seen_at"}):
                raise ValueError("月表与数据库字段或编号不符")
            pending.remove(vid)
        if pending:
            raise ValueError("月表有缺行")
    return videos, excluded


def report(trial, sources, start):
    begin = datetime.fromisoformat(start)
    if begin.tzinfo is None or begin.second or begin.microsecond:
        raise ValueError("开始时间须带时区且为整分钟")
    begin = begin.astimezone(CST)
    end = begin + timedelta(minutes=5)
    if end > datetime.now(CST):
        raise ValueError("五分钟窗口尚未结束")
    if not trial.is_dir():
        raise ValueError("缺少试验目录")
    timing = trial / "timing.json"
    if timing.is_file():
        frozen = json.loads(timing.read_text(encoding="utf-8"))
        if begin != datetime.fromisoformat(frozen["start"]) or end != datetime.fromisoformat(frozen["end"]):
            raise ValueError("测速时间与开跑时登记的窗口不符")
    accounts, totals, filled = {}, Counter(), Counter()
    by_minute = [0] * 5
    for account in ACCOUNTS:
        name = account.split("_", 1)[1]
        with readonly(sources / (account + ".sqlite")) as db:
            identity, = db.execute("SELECT profile,name,handle FROM source")
            if identity[1] != name or not all(identity):
                raise ValueError("原库身份不符")
            baseline = {vid for vid, in db.execute("SELECT id FROM cards")}
        folder = trial / account
        csvs = {p.stem for p in folder.glob("*.csv") if MONTH.fullmatch(p.stem)}
        dbs = {p.stem for p in folder.glob("*.sqlite") if MONTH.fullmatch(p.stem)}
        if csvs - dbs:
            raise ValueError("缺少对应的月度数据库")
        first = {}
        rows = excluded = 0
        for month in sorted(csvs):
            videos, other = published(folder / (month + ".sqlite"), identity)
            rows += len(videos)
            excluded += other
            for vid, row in videos.items():
                at = datetime.fromisoformat(row.get("first_seen_at",row["retrieved_at"]))
                if at.tzinfo is None:
                    raise ValueError("采集时间缺少时区")
                if vid not in first or at < first[vid][0]:
                    first[vid] = (at, row)
        minutes = [0] * 5
        overlap = 0
        for vid, (at, row) in first.items():
            filled.update(k for k, v in row.items() if v)
            if vid in baseline:
                overlap += 1
            elif begin <= at < end:
                minutes[(at - begin) // timedelta(minutes=1)] += 1
        counts = dict(months=len(csvs), pending=len(dbs - csvs), videos=len(first),
                      duplicates=rows-len(first), excluded=excluded, overlap=overlap,
                      novel=len(first)-overlap)
        accounts[name] = dict(per_minute=minutes, **counts)
        totals.update(counts)
        by_minute = [a+b for a, b in zip(by_minute, minutes)]
    rates = {k: round(filled[k] / totals["videos"], 4) if totals["videos"] else None
             for k in FIELDS if k != "escaped_fields"}
    return dict(start=begin.isoformat(), end=end.isoformat(), accounts=accounts, totals=dict(totals),
                per_minute=by_minute, average=sum(by_minute)/5, all_at_least_900=min(by_minute)>=900,
                nonempty_ratio=rates)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trial", type=Path, required=True)
    parser.add_argument("--sources", type=Path, required=True)
    parser.add_argument("--start", required=True)
    args = parser.parse_args()
    try:
        print(json.dumps(report(args.trial, args.sources, args.start), ensure_ascii=False))
    except (ValueError, TypeError, KeyError, OSError, sqlite3.Error, csv.Error) as exc:
        raise SystemExit(f"月度测速未完成，请核对完整时间段、来源与月表（{type(exc).__name__}）") from None
