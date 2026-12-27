"""Read the collector CSVs as text, merge by exact video ID and audit exclusions."""
import csv
import json
import re
import sqlite3
from collections import Counter
from datetime import datetime, timedelta, timezone
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory

BJT = timezone(timedelta(hours=8))
METRICS = ("likes", "comments", "favorites", "shares", "forwards", "plays")
RAW = ("account", "video_id", "title", "title_status", "published_at", "published_text",
       "page_published_minute_bjt", "id_time_bjt", "analysis_month", "analysis_year",
       "id_year", "id_month", "month_basis", "retrieved_at", "profile_count_raw", *METRICS)
FIELDS = ["account", "video_id", "title", "title_status", "text", "month", "date",
          "time_source", "boundary_proxy", "retrieved_date", "profile_count_raw", *METRICS]
CREDIT = re.compile(r"[（(]\s*(?:[\u4e00-\u9fff]{2,10}(?:日报|报|社|网))?(?:记者|通讯员|编辑|来源[:：]|剪辑|视频制作|拍摄[:：])[^()（）]{1,90}[）)]")
META = re.compile(r"#(?:媒体原创|媒体精选计划|抖音热点|抖音小助手|dou上热门)(?=\s|#|$)", re.I)
MARKUP = re.compile(r"https?://[^\s，。！？、；…]+|[@＠][^\s#@＠，。！？、；:：!?.,;…（）()【】“”]+|[\u200b\ufeff]|#")
TRUNCATED = re.compile(r"truncat|截断|incomplete", re.I)
DATE = re.compile(r"(\d{4})[-年/.](\d{1,2})[-月/.](\d{1,2})")
MONTH = re.compile(r"(\d{4})[-年/.](\d{1,2})月?")


def clean_text(title):
    # Keep words inside topic hashtags: a hashtag may contain the entire headline.
    text = MARKUP.sub(" ", META.sub(" ", CREDIT.sub(" ", title)))
    return " ".join(text.split())


def moment(value):
    if not value:
        return None
    try:
        if re.fullmatch(r"\d{10}|\d{13}", value):
            dt = datetime.fromtimestamp(int(value[:10]), BJT)
        else:
            dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
            dt = dt.astimezone(BJT) if dt.tzinfo else dt.replace(tzinfo=BJT)
    except (ValueError, OverflowError, OSError):
        m = DATE.search(value)
        if not m:
            return None
        clock = re.search(r"(\d{1,2}):(\d{2})", value[m.end():])
        if clock and (int(clock[1]) > 23 or int(clock[2]) > 59):
            return None
        try:
            dt = datetime(*map(int, m.groups()), tzinfo=BJT)
        except ValueError:
            return None
    return dt if 2016 <= dt.year and dt.date() <= datetime.now(BJT).date() else None


def count(s):
    """Rounded 万/亿, intervals like 10万+, and missing values are not exact counts."""
    if re.fullmatch(r"(?:\d+|\d{1,3}(?:,\d{3})+)(?:\.0+)?", s):
        value = int(s.split(".")[0].replace(",", ""))
        if value <= 2**53:
            return value
    return None


def get_time(rows, audit):
    explicit, proxies, months = set(), set(), set()
    for row in rows:
        for name in ("page_published_minute_bjt", "published_at", "published_text"):
            dt = moment(row[name])
            if dt:
                explicit.add(dt.date())
            elif row[name]:
                audit["invalid_" + name] += 1
        if dt := moment(row["id_time_bjt"]):
            proxies.add(dt.date())
        for prefix in ("analysis", "id"):
            field = row[prefix + "_month"]
            if not field:
                continue
            m = MONTH.fullmatch(field) or MONTH.fullmatch(row[prefix + "_year"] + "-" + field)
            ym = f"{m[1]}-{int(m[2]):02d}" if m else ""
            if m and 1 <= int(m[2]) <= 12 and "2016-01" <= ym <= datetime.now(BJT).strftime("%Y-%m"):
                months.add(ym)
            else:
                audit["invalid_month"] += 1
    if len(explicit) > 1:
        raise ValueError("conflicting_page_dates")
    if explicit:
        day, source = explicit.pop(), "page"
        if (proxies and proxies != {day}) or months - {day.isoformat()[:7]}:
            audit["page_overrode_other_time"] += 1
    else:
        if len(proxies) > 1 or len(months) > 1:
            raise ValueError("conflicting_proxy_times")
        if proxies:
            day, source = proxies.pop(), "id_time_bjt"
        else:
            vid = rows[0]["video_id"]
            dt = moment(str(int(vid) >> 32)) if len(vid) == 19 else None
            if dt and (not months or dt.strftime("%Y-%m") in months):
                day, source = dt.date(), "id_proxy"
            elif months:
                if dt:
                    audit["id_month_conflict"] += 1
                return months.pop(), "", "month_only", ""
            else:
                raise ValueError("no_valid_date")
        if months and day.isoformat()[:7] not in months:
            raise ValueError("conflicting_proxy_times")
    boundary = source != "page" and (day.day == 1 or (day + timedelta(days=1)).day == 1)
    return day.isoformat()[:7], day.isoformat(), source, int(boundary)


def safe_csv(value):
    return "'" + value if isinstance(value, str) and value.lstrip().startswith(("=", "+", "-", "@")) else value


def merged(rows, audit, include_truncated):
    if len({r["account"] for r in rows}) != 1:
        raise ValueError("account_conflict")
    if not rows[0]["account"]:
        raise ValueError("missing_account")
    rows.sort(key=lambda r: (moment(r["retrieved_at"]) or datetime.min.replace(tzinfo=BJT),
                             len(r["title"]), r["title"]), reverse=True)
    titles = [r for r in rows if r["title"]]
    if not titles:
        raise ValueError("missing_title")
    intact = [r for r in titles if not TRUNCATED.search(r["title_status"])]
    if not intact and not include_truncated:
        raise ValueError("possible_truncation")
    best = (intact or titles)[0]
    if len({r["title"] for r in titles}) > 1:
        audit["changed_title"] += 1
    text = clean_text(best["title"])
    if not re.search(r"\w", text):
        raise ValueError("empty_after_cleaning")
    month, day, source, boundary = get_time(rows, audit)
    # Use a single snapshot for all interactions, never a sum of duplicate observations.
    same = [r for r in rows if not r["title"] or r["title"] == best["title"]]
    snapshots = [r for r in same if any(count(r[m]) is not None for m in METRICS)]
    if any(r["title"] and r["title"] != best["title"] and
           any(count(r[m]) is not None for m in METRICS) for r in rows):
        audit["discarded_other_title_metrics"] += 1
    snap = snapshots[0] if snapshots else best
    retrieved = moment(snap["retrieved_at"])
    retrieved_date = retrieved.date().isoformat() if retrieved else ""
    if retrieved_date and (month > retrieved_date[:7] or (day and day > retrieved_date)):
        raise ValueError("posted_after_retrieval")
    values = {m: count(snap[m]) for m in METRICS}
    for key, value in values.items():
        if value is None and snap[key]:
            audit["invalid_" + key] += 1
    return dict(account=best["account"], video_id=best["video_id"], title=best["title"],
                title_status=best["title_status"], text=text, month=month, date=day,
                time_source=source, boundary_proxy=boundary, retrieved_date=retrieved_date,
                profile_count_raw=snap["profile_count_raw"], **values)


def clean(files: list[Path], out: Path, start=None, end=None, include_truncated=False, page_only=False):
    audit = Counter()
    with TemporaryDirectory(dir=out) as tmp, \
            (out / "excluded.csv").open("w", encoding="utf-8-sig", newline="") as f:
        log = csv.writer(f)
        log.writerow(["account", "video_id", "reason", "rows"])
        con = sqlite3.connect(str(Path(tmp) / "raw.db"))
        try:
            con.row_factory = sqlite3.Row
            con.execute("CREATE TABLE raw (" + ",".join(f"{s} TEXT" for s in RAW) + ")")
            for path in files:
                with path.open("r", encoding="utf-8-sig", newline="") as handle:
                    reader = csv.DictReader(handle, strict=True)
                    names = reader.fieldnames or []
                    if len(set(names)) != len(names) or not {"account", "video_id"} <= set(names):
                        raise ValueError(f"{path} 表头缺少 account 或 video_id，或存在重名列")
                    for row in reader:
                        audit["input_rows"] += 1
                        if None in row or None in row.values():
                            raise ValueError(f"{path} 第 {reader.line_num} 行字段数量不符，请检查是否仍在写入")
                        uid = row["video_id"].strip()
                        if not re.fullmatch(r"[0-9]{1,20}", uid):
                            log.writerow([safe_csv(row["account"]), safe_csv(uid), "invalid_id", 1])
                            audit["drop_invalid_id"] += 1
                            continue
                        if "title" in row.get("escaped_fields", "") and row.get("title", "").startswith("'"):
                            row["title"] = row["title"][1:]
                        con.execute("INSERT INTO raw VALUES (" + ",".join("?" for _ in RAW) + ")",
                                    tuple(row.get(k, "").strip() for k in RAW))
            con.execute("CREATE INDEX videos ON raw(video_id)")
            for uid, group in groupby(con.execute("SELECT * FROM raw ORDER BY video_id"),
                                      key=lambda r: r["video_id"]):
                rows = list(group)
                audit["unique_ids"] += 1
                audit["duplicate_rows"] += len(rows) - 1
                try:
                    record = merged(rows, audit, include_truncated)
                    if page_only and record["time_source"] != "page":
                        raise ValueError("proxy_excluded")
                    if (start and record["month"] < start) or (end and record["month"] > end):
                        raise ValueError("outside_period")
                except ValueError as exc:
                    audit["drop_" + str(exc)] += 1
                    log.writerow([safe_csv(rows[0]["account"]), uid, str(exc), len(rows)])
                    continue
                audit["kept"] += 1
                audit["source_" + record["time_source"]] += 1
                audit["proxy_edge"] += record["boundary_proxy"] or 0
                yield record
        finally:
            con.close()
        (out / "cleaning.json").write_text(json.dumps(dict(audit), indent=2), encoding="utf-8")
