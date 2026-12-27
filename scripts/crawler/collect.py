"""Collect public Douyin chart entries. Python 3.11+, standard library only."""
import argparse
import csv
import json
import math
import os
import re
import subprocess
import sys
import time
import tomllib
from datetime import date, datetime, timezone, timedelta
from html.parser import HTMLParser
from http.client import HTTPConnection, HTTPException
from pathlib import Path
from urllib.parse import urlencode

BASE = "https://www.wenguatang.com/"
INDEX = BASE + "top100.html"
CST = timezone(timedelta(hours=8))
PERIODS = {"today": "日榜", "week": "周榜", "month": "月榜"}
HEADERS = ["#", "视频 / 达人", "类型", "点赞", "评论", "转发", "时长"]
FIELDS = ("account video_id video_url title title_status published_at likes comments "
          "forwards shares favorites plays period period_label rank snapshot_date "
          "retrieved_at source_url escaped_fields").split()


def get_bytes(url):
    # Retry transient network failures once, never an HTTP denial.
    for attempt in range(2):
        result = subprocess.run(
            ["curl", "-q", "-sS", "--max-time", "20", "--max-filesize", "4000000",
             "--proto", "=https", "--write-out", "\n%{http_code}", url],
            capture_output=True, timeout=25,
            env={k: v for k, v in os.environ.items() if k != "DTK_API_KEY"},
        )
        data, _, status = result.stdout.rpartition(b"\n")
        if status not in (b"000", b"200") and re.fullmatch(rb"[1-5][0-9]{2}", status):
            raise ValueError(f"HTTP {status.decode()}，采集停止")
        if result.returncode not in (28, 35, 56) or attempt:
            break
        time.sleep(3)
    if result.returncode:
        raise ValueError(f"curl 读取失败，退出码 {result.returncode}")
    if status != b"200":
        raise ValueError("未获得有效 HTTP 状态")
    return data


def board_links(html):
    # Only follow filenames offered by this site's date selector.
    found = {}
    for digits in re.findall(r'<option\s+value=["\x27]top100_(\d{8})\.html["\x27]', html):
        try:
            day = datetime.strptime(digits, "%Y%m%d").date()
        except ValueError:
            continue
        found[day.isoformat()] = BASE + f"top100_{digits}.html"
    return found


def snapshot(html):
    m = re.search(r"最新榜期：\s*<b>(\d{4}-\d{2}-\d{2})</b>", html)
    if not m:
        raise ValueError("未识别榜单日期，页面结构可能已改变")
    return date.fromisoformat(m[1]).isoformat()


class ChartRows(HTMLParser):
    """Preserve cell boundaries: the second cell has a title and a separate author."""
    def __init__(self):
        super().__init__()
        self.rows = []
        self.cells = None
        self.part = None

    def handle_starttag(self, tag, attrs):
        values = dict(attrs)
        if tag == "tr":
            self.cells, self.title, self.author, self.href = [], "", "", ""
        elif self.cells is not None:
            if tag in ("td", "th"):
                self.cells.append("")
            elif tag == "a" and values.get("class") == "vt":
                self.part = "title"
                self.href = values.get("href") or ""
            elif tag == "div" and values.get("class") == "sub":
                self.part = "author"

    def handle_data(self, data):
        if self.cells:
            self.cells[-1] += data
            if self.part == "title":
                self.title += data
            elif self.part == "author":
                self.author += data

    def handle_endtag(self, tag):
        if tag in ("a", "div", "td", "tr"):
            self.part = None
        if tag == "tr" and self.cells is not None:
            account = self.author.rsplit(" · ", 1)[0].strip()
            self.rows.append(([v.strip() for v in self.cells], account, self.title, self.href))
            self.cells = None


def parse_board(html, url, accounts, periods):
    day = snapshot(html)
    rows = []
    for period in sorted(periods):
        # Do not infer a publication timestamp from a ranking or a video ID.
        pane = re.search(rf'data-p="{period}"[^>]*>(.*?)</table>', html, re.S)
        if not pane or 'data-p="' in pane[1]:
            raise ValueError(f"未找到独立的 {period} 榜")
        label = re.search(r'榜期\s*<b>([^<]+)</b>\s*·\s*样本\s*(\d+)\s*条', pane[1])
        if not label or not label[1].endswith(f"（{PERIODS[period]}）"):
            raise ValueError(f"{period} 榜期格式异常")
        if period == "today" and label[1] != day + "（日榜）":
            raise ValueError("日榜日期与页面日期不一致")
        table = ChartRows()
        table.feed(pane[1])
        table.close()
        if not table.rows or table.rows[0][0] != HEADERS:
            raise ValueError("榜单表头变化，拒绝猜测互动字段")
        if len(table.rows) - 1 != int(label[2]):
            raise ValueError("榜单行数与声明不符")
        for cells, account, title, href in table.rows[1:]:
            if len(cells) != len(HEADERS) or not account or not cells[0].isdigit():
                raise ValueError("榜单行结构不符")
            if account not in accounts:
                continue
            link = re.fullmatch(r"https://www\.iesdouyin\.com/share/(video|slides|note)/([0-9]+)/?", href.split("?", 1)[0])
            if not link:
                raise ValueError("未识别目标账号的作品链接")
            if link[1] != "video":
                continue
            status = "missing" if not title.strip() else ("possible_truncation" if len(title) >= 40 else "displayed")
            rows.append(dict(account=account, video_id=link[2],
                             video_url=f"https://www.douyin.com/video/{link[2]}",
                             title=title, title_status=status, published_at="",
                             likes=cells[3], comments=cells[4], forwards=cells[5],
                             period=period, period_label=label[1], rank=cells[0],
                             snapshot_date=day, source_url=url))
    return rows


def now():
    return datetime.now(CST).isoformat(timespec="seconds")


def public_rows(accounts, periods, start, end, wait):
    page = get_bytes(INDEX).decode("utf-8-sig")
    first = snapshot(page)
    links = board_links(page)
    links[first] = INDEX
    dates = sorted((d for d in links if start <= d <= end), reverse=True)
    if not dates:
        raise ValueError(f"所选范围没有榜单，公开目录仅有 {len(links)} 期，{min(links)} 至 {max(links)}，日期不连续")
    for d in dates:
        if d != first:
            time.sleep(wait)
            page = get_bytes(links[d]).decode("utf-8-sig")
        if snapshot(page) != d:
            raise ValueError(f"{d} 实际页面日期不符")
        stamp = now()
        batch = parse_board(page, links[d], accounts, periods)
        print(f"{d} 目标视频上榜 {len(batch)} 条（跨页去重前）", file=sys.stderr)
        for row in batch:
            yield dict(row, retrieved_at=stamp)


def dtk_get(port, path, key):
    # Loopback only. http.client does not consult proxy variables or follow redirects.
    conn = HTTPConnection("127.0.0.1", port, timeout=25)
    try:
        conn.request("GET", path, headers={"Authorization": "Bearer " + key})
        response = conn.getresponse()
        if response.status not in (200, 202):
            raise ValueError(f"本机 DTK 返回 HTTP {response.status}，采集停止")
        raw = response.read(8_000_001)
        if len(raw) > 8_000_000:
            raise ValueError("DTK 响应超过 8 MB")
        body = json.loads(raw)
        if not isinstance(body, dict) or body.get("success") is not True:
            raise ValueError("DTK 请求未成功")
        return response.status, body
    except (OSError, HTTPException, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError("本机 DTK 无法连接或响应无效，请检查已授权服务、端口和版本") from exc
    finally:
        conn.close()


def dtk_page(port, key, params):
    status, envelope = dtk_get(port, "/api/v1/douyin/user/posts?" + urlencode(params), key)
    if status == 200:
        return envelope["data"], envelope["meta"]
    task_id = envelope["data"]["task_id"]
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", task_id):
        raise ValueError("无效的 DTK 任务 ID")
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        time.sleep(1)
        _, response = dtk_get(port, "/api/v1/tasks/" + task_id, key)
        task = response["data"]
        if task["state"] == "done":
            return task["data"], task["result_meta"]
        if task["state"] not in {"queued", "running"}:
            raise ValueError("DTK 作者列表任务失败，未生成数据")
    raise ValueError("DTK 等待任务超时，采集停止")


def dtk_row(item, account, author_id, start, end, stamp):
    if item["platform"] != "douyin":
        raise ValueError("收到非抖音作品")
    if item["kind"] != "video" or item.get("is_private") is not False or item.get("is_deleted") is not False:
        return None
    author = item["author"]
    if not isinstance(author, dict) or author.get("nickname") != account or author.get("sec_uid") != author_id:
        raise ValueError(f"{account} 的返回作者与配置不一致")
    video_id = item["content_id"]
    if not isinstance(video_id, str) or not re.fullmatch("[0-9]+", video_id):
        raise ValueError("DTK 作品 ID 缺失或被转成了数字")
    published = item.get("created_at")
    if not published:
        raise ValueError("作品的发布时间缺失，无法核对日期")
    moment = datetime.fromisoformat(published)
    if moment.tzinfo is None:
        raise ValueError("DTK 发布时间缺少时区")
    moment = moment.astimezone(CST)
    if not start <= moment.date().isoformat() <= end:
        return None
    stats = item["stats"]
    if not isinstance(stats, dict):
        raise ValueError("DTK 互动字段结构无效")
    counts = {}
    for field, name in (("likes", "digg_count"), ("comments", "comment_count"),
                        ("shares", "share_count"), ("favorites", "collect_count"),
                        ("plays", "play_count")):
        value = stats.get(name)
        if value is not None and (type(value) is not int or value < 0):
            raise ValueError(f"DTK 计数无效 {name}")
        counts[field] = None if field == "plays" and value == 0 else value
    return dict(account=account, video_id=video_id, video_url=f"https://www.douyin.com/video/{video_id}",
                title=item["title"], description=item["description"],
                title_status="first_line" if item["title"] else "missing",
                published_at=moment.isoformat(), period_label="", retrieved_at=stamp,
                dtk_fetched_at=item["fetched_at"], source_url=f"https://www.douyin.com/user/{author_id}",
                **counts)


def dtk_rows(profiles, port, start, end, wait, max_pages):
    if type(port) is not int or not 1 <= port <= 65535 or type(max_pages) is not int or max_pages < 1:
        raise ValueError("DTK 端口或每账号页数设置无效")
    if not profiles or any(not isinstance(x, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,256}", x)
                           for x in profiles.values()):
        raise ValueError("请为每个目标填写已核对的公开主页 ID")
    if len(set(profiles.values())) != len(profiles):
        raise ValueError("多个账号使用相同的主页 ID")
    key = os.getenv("DTK_API_KEY")
    if not key or not re.fullmatch(r"[!-~]+", key):
        raise ValueError("请通过环境变量 DTK_API_KEY 提供本机服务凭据")
    first = True
    for account, author_id in profiles.items():
        params = {"sec_user_id": author_id, "count": 20, "wait": 10}
        seen = set()
        items = []
        for page_number in range(1, max_pages + 1):
            if not first:
                time.sleep(wait)
            first = False
            page, meta = dtk_page(port, key, params)
            if not isinstance(meta, dict) or meta.get("guest_fallback"):
                raise ValueError(f"{account} 缺少必要元数据或 DTK 降为访客结果，拒绝混入")
            if not isinstance(page, dict) or not isinstance(page.get("items"), list) or type(page.get("has_more")) is not bool:
                raise ValueError("DTK 分页数据无效")
            stamp = now()
            for item in page["items"]:
                row = dtk_row(item, account, author_id, start, end, stamp)
                if row is not None:
                    items.append(row)
            if not page["has_more"]:
                break
            cursor = page.get("cursor")
            if not isinstance(cursor, str) or not cursor or cursor in seen:
                raise ValueError("DTK 下一页游标为空或重复")
            seen.add(cursor)
            params["cursor"] = cursor
        coverage = "page_limit" if page["has_more"] else "api_end"
        print(f"{account} 读取 {page_number} 页，{coverage}，筛选后 {len(items)} 条（去重前）", file=sys.stderr)
        for row in items:
            yield dict(row, coverage=coverage)


def unique_rows(rows):
    # Newest issue comes first. The same weekly/monthly chart can appear on multiple pages.
    seen = set()
    for row in rows:
        key = row["account"], row["video_id"], row["period_label"]
        if key not in seen:
            seen.add(key)
            yield row


def spreadsheet_row(row):
    safe = dict(row)
    escaped = []
    for key, value in row.items():
        if isinstance(value, str) and value.lstrip().startswith(("=", "@", "+", "-")):
            safe[key] = "'" + value
            escaped.append(key)
    safe["escaped_fields"] = "|".join(escaped)
    return safe


def save(rows, output):
    output = Path(output)
    if output.exists():
        raise ValueError("输出文件已存在，请另选 --output 路径")
    rows = list(unique_rows(rows))
    if not rows:
        raise ValueError("未找到匹配的作品，未写入文件")
    with output.open("x", newline="", encoding="utf-8-sig") as f:
        fields = FIELDS + (["description", "dtk_fetched_at", "coverage"] if "coverage" in rows[0] else [])
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow(spreadsheet_row(row))
    for account in sorted({r["account"] for r in rows}):
        items = [r for r in rows if r["account"] == account]
        print(f"{account} {len(items)} 行，{len({r['video_id'] for r in items})} 个作品")
    print(f"{output} 共 {len(rows)} 行，{len({r['video_id'] for r in rows})} 个作品")


def run(cfg, output):
    accounts = cfg["accounts"]
    if not isinstance(accounts, list) or not accounts or not all(isinstance(a, str) and a.strip() == a and a for a in accounts):
        raise ValueError("accounts 须为非空账号名数组")
    start = date.fromisoformat(cfg.get("start") or "0001-01-01").isoformat()
    end = date.fromisoformat(cfg.get("end") or "9999-12-31").isoformat()
    wait = float(cfg.get("interval_seconds", 2))
    if start > end or not math.isfinite(wait) or wait < 1:
        raise ValueError("请检查起止日期和请求间隔（至少 1 秒）")
    if cfg["mode"] == "public":
        periods = set(cfg["periods"])
        if not periods or not periods <= PERIODS.keys():
            raise ValueError("periods 允许 today、week、month")
        results = public_rows(set(accounts), periods, start, end, wait)
    elif cfg["mode"] == "dtk":
        dtk = cfg["dtk"]
        profiles = {a: dtk["profiles"][a] for a in accounts}
        results = dtk_rows(profiles, dtk["port"], start, end, wait, dtk["max_pages"])
    else:
        raise ValueError("mode 须为 public 或 dtk")
    save(results, output)


def main():
    parser = argparse.ArgumentParser(description="抖音媒体作品与互动数据采集")
    parser.add_argument("--config", type=Path, default=Path(__file__).with_name("config.toml"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        with args.config.open("rb") as f:
            run(tomllib.load(f), args.output)
    except (subprocess.TimeoutExpired, TimeoutError):
        sys.exit("网络连接失败或超时，采集停止")
    except (TypeError, ValueError, KeyError, OSError) as e:
        sys.exit(f"采集失败：{e}")


if __name__ == "__main__":
    main()
