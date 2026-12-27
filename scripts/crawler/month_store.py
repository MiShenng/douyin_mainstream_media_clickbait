"""One Edge account per directory and one audited CSV per visible month."""
import csv
import fcntl
import json
import re
import sqlite3
from contextlib import ExitStack, closing
from datetime import datetime
from pathlib import Path

from collect import CST, now, spreadsheet_row

METRICS = ("likes", "comments", "favorites", "shares", "forwards", "plays", "profile_count_raw")
FIELDS = ("account video_id video_url title title_status published_at published_text "
          "likes comments favorites shares forwards plays profile_count_raw retrieved_at "
          "source_url group_month id_year id_month escaped_fields").split()


def identify(path):
    match = re.fullmatch(r"/(video|note|slides|article)/([0-9]{1,32})/?", path)
    if not match:
        raise ValueError("未知作品链接")
    return match[2], "album" if match[1] in ("note", "slides") else match[1]


def published_date(value, group_month):
    match = re.fullmatch(r"(\d{4})[-./年](\d{1,2})[-./月](\d{1,2})日?(?: (\d{1,2}):(\d{2})(?::(\d{2}))?)?", value)
    if not match:
        return ""
    try:
        published = datetime(*(int(n) for n in match.groups("0")))
    except ValueError:
        return ""
    if published.strftime("%Y-%m") != group_month:
        raise ValueError("可见发布日期与网页分组月份不一致")
    return value


def present(row):
    fields = {k for k in ("title", "published_at", "published_text", *METRICS) if row[k]}
    if row["title_status"] == "profile_display":
        fields.add("unclipped")
    return fields


class MonthStore:
    def __init__(self, out: Path, source: Path, month: str):
        if not re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])", month):
            raise ValueError("月份格式应为 YYYY-MM")
        self.out, self.source, self.month = Path(out), Path(source).resolve(), month
        self.path, self.csv = self.out / f"{month}.sqlite", self.out / f"{month}.csv"
        self.stack = ExitStack()

    def __enter__(self):
        try:
            self._open()
            return self
        except BaseException:
            self.stack.close()
            raise

    def __exit__(self, *args):
        self.stack.close()

    def _open(self):
        if self.out.is_symlink() or self.out.resolve() == self.source.parent:
            raise ValueError("月度结果需要独立目录")
        self.old = self.stack.enter_context(closing(sqlite3.connect(
            self.source.as_uri()+"?mode=ro", uri=True)))
        sources = self.old.execute("SELECT profile,name,handle FROM source").fetchall()
        if len(sources) != 1 or not all(isinstance(v, str) and v.strip() for v in sources[0]):
            raise ValueError("来源身份缺失或不唯一")
        profile, name, handle = sources[0]
        self.target = dict(profile=profile, name=name, handle=handle)
        self.out.mkdir(parents=True, exist_ok=True)
        marker = self.out / ".monthly.json"
        if any(x.is_symlink() for x in self.out.iterdir()) or (
                not marker.exists() and any(self.out.iterdir())):
            raise ValueError("输出目录不属于月度采集器")
        lock = self.stack.enter_context(marker.open("a+", encoding="utf-8"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        lock.seek(0)
        stored = lock.read()
        if not stored:
            json.dump(self.target, lock, ensure_ascii=False)
            lock.flush()
        elif json.loads(stored) != self.target:
            raise ValueError("月份输出目录与来源账号不符")
        new = not self.path.exists()
        if new and self.csv.exists():
            raise ValueError("月度 CSV 缺少断点库")
        self.db = self.stack.enter_context(closing(sqlite3.connect(self.path)))
        identity = (profile, name, handle, self.month)
        if new:
            with self.db:
                self.db.execute("BEGIN")
                self.db.execute("CREATE TABLE source(profile TEXT, name TEXT, handle TEXT, month TEXT)")
                self.db.execute("INSERT INTO source VALUES(?,?,?,?)", identity)
                self.db.execute("CREATE TABLE cards(id TEXT PRIMARY KEY, kind TEXT NOT NULL, payload TEXT)")
        elif self.db.execute("SELECT * FROM source").fetchall() != [identity]:
            raise ValueError("断点账号或月份不匹配")

    def _row(self, card, vid, stamp):
        title = card["title"].strip()
        raw = card.get("date", "").strip()
        row = dict(account=self.target["name"], video_id=vid, group_month=self.month,
                   video_url=f"https://www.douyin.com/video/{vid}", title=title,
                   title_status=("missing" if not title else "possible_truncation"
                                 if title.endswith(("…", "...")) else "profile_display"),
                   published_at=published_date(raw, self.month), published_text=raw, retrieved_at=stamp,
                   source_url=self.target["profile"], id_year="", id_month="")
        if len(vid) == 19:
            estimated = datetime.fromtimestamp(int(vid) >> 32, CST)
            if 2016 <= estimated.year and estimated <= datetime.now(CST):
                row.update(id_year=estimated.strftime("%Y"), id_month=estimated.strftime("%m"))
        for field in METRICS:
            value = card.get(field, "").strip()
            if value and not re.fullmatch(r"\d[\d,]*(?:\.\d+)?[万亿]?\+?", value):
                raise ValueError(f"无法辨认主页计数 {field}")
            row[field] = value
        return row

    def put(self, cards: list[dict]) -> int:
        if not cards:
            raise ValueError("空批次不能确认完成")
        added, stamp = 0, now()
        with self.db:
            for card in cards:
                if card.get("month") != self.month:
                    raise ValueError("网页分组与目标月不一致")
                vid, kind = identify(card["path"])
                old = self.db.execute("SELECT kind,payload FROM cards WHERE id=?", (vid,)).fetchone()
                if old and old[0] != kind:
                    raise ValueError("同一作品类型冲突")
                row = self._row(card, vid, stamp) if kind == "video" else None
                if old and (not row or not present(json.loads(old[1])) < present(row)):
                    continue
                if old:
                    previous = json.loads(old[1])
                    row["first_seen_at"] = previous.get("first_seen_at",previous["retrieved_at"])
                payload = json.dumps(row, ensure_ascii=False) if row else None
                if old:
                    self.db.execute("UPDATE cards SET payload=? WHERE id=?", (payload, vid))
                else:
                    self.db.execute("INSERT INTO cards VALUES(?,?,?)", (vid, kind, payload))
                    added += int(kind == "video")
        return added

    def finish(self, paths: list[str]) -> dict:
        ordered = {}
        for path in paths:
            vid, kind = identify(path)
            if ordered.setdefault(vid, kind) != kind:
                raise ValueError("末页出现作品类型冲突")
        if not ordered or ordered != dict(self.db.execute("SELECT id,kind FROM cards")):
            raise ValueError("整月网页编号或类型与断点库不符")
        videos = [vid for vid, kind in ordered.items() if kind == "video"]
        # Read the source in one short query. Never hold a read transaction while scrolling.
        previous = {vid for (vid,) in self.old.execute("SELECT id FROM cards WHERE kind='video'")}
        overlap = len(previous.intersection(videos))
        def rows():
            for vid in videos:
                raw, = self.db.execute("SELECT payload FROM cards WHERE id=?", (vid,)).fetchone()
                row = json.loads(raw)
                row.pop("first_seen_at",None)
                yield spreadsheet_row(row)
        temp = self.csv.with_suffix(".csv.part")
        with temp.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            writer.writerows(rows())
        with temp.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            if reader.fieldnames != FIELDS or any(a != b for a, b in zip(reader, rows(), strict=True)):
                raise ValueError("月度 CSV 逐字段对账失败")
        temp.replace(self.csv)
        return dict(video=len(videos), excluded=len(ordered)-len(videos), overlap=overlap,
                    novel=len(videos)-overlap)
