"""Collect bounded groups through the public date menu of one dedicated Edge window."""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

from collect import now
from month_store import MonthStore, identify


class NoEarlierGroup(ValueError):
    """No older group became visible after all bounded waits."""


class MissingMonthGroup(ValueError):
    """The selected month is absent between two visible calendar neighbours."""


EDGE = """
on run argv
  set wid to (item 1 of argv) as integer
  set tid to (item 2 of argv) as integer
  set expected to item 3 of argv
  set operation to item 4 of argv
  if application "Microsoft Edge" is not running then return "no browser"
  tell application "Microsoft Edge"
    tell window id wid
      if (count of tabs) is not 1 or (id of active tab as integer) is not tid then return "changed"
      tell tab id tid
        if (URL as text) is not in {expected, expected & "/"} or title contains "验证" then return "changed"
        return execute javascript operation
      end tell
    end tell
  end tell
end run
"""


def emit(**event):
    print(json.dumps(dict(time=now(), **event), ensure_ascii=False), flush=True)


class Window:
    def __init__(self, window, tab, target):
        if not re.fullmatch(r"https://www\.douyin\.com/user/MS4w[A-Za-z0-9_-]{20,100}", target["profile"]):
            raise ValueError("需要已核实的主页直链")
        self.js = Path(__file__).with_name("monthly.js").read_text(encoding="utf-8")
        self.window, self.tab, self.target = window, tab, target
        self.origin = None

    def call(self, action, month, paths=()):
        args = [self.target,action,month,self.origin,paths]
        code = f"({self.js})(...{json.dumps(args)})"
        proc = subprocess.run(["osascript","-e",EDGE,str(self.window),str(self.tab),
                               self.target["profile"],code],capture_output=True,text=True,timeout=45)
        if proc.returncode or not proc.stdout.startswith("{"):
            raise ValueError("测试窗、页面或浏览器权限变化，停止")
        result = json.loads(proc.stdout)
        if "stop" in result:
            raise ValueError(result["stop"])
        self.origin = result["origin"]
        return result

    def verify(self, month, wait):
        for attempt in range(8):
            state = self.call("identity",month)
            if state.get("verified"):
                return
            if state.get("filtered") and not attempt:
                self.call("open",month)
                time.sleep(0.45)
                self.call("reset",month)
            time.sleep(wait)
        raise ValueError("未能在专用测试窗核实账号和抖音号")

    def select(self, month):
        for action in ("open","year","month"):
            if self.call(action,month).get("pending"):
                raise ValueError("日期选择时作品栏尚未就绪")
            time.sleep(0.45)


def capture(window, store, wait, limit, pause):
    month = store.month
    paths = []
    newer = None
    previous = None
    gap_reads = 0
    year, number = map(int, month.split("-"))
    expected_gap = [
        f"{year+1}-01" if number == 12 else f"{year}-{number+1:02d}",
        f"{year-1}-12" if number == 1 else f"{year}-{number-1:02d}",
    ]
    reselected = False
    idle = new = 0
    started = time.monotonic()
    scroll_ms = 0
    if pause.exists():
        raise ValueError("用户已请求暂停")
    window.select(month)
    for batch in range(1,limit+1):
        if pause.exists():
            raise ValueError("用户已请求暂停")
        time.sleep(wait)
        read_start = time.monotonic()
        page = window.call("read",month,paths)
        read_ms = round((time.monotonic()-read_start)*1000)
        if page.get("pending"):
            gap_reads = gap_reads + 1 if page.get("gap") == expected_gap else 0
            if not paths and batch >= 6 and gap_reads >= 3:
                raise MissingMonthGroup(f"选中 {month}，列表从 {expected_gap[0]} 跳至 {expected_gap[1]}")
            if paths or batch >= 6:
                raise ValueError("月份选择或列表未稳定")
            continue
        gap_reads = 0
        if page["month"] != month:
            raise ValueError("月份已变化")
        cards = page["cards"]
        current = page["paths"]
        offset = page["offset"]
        boundary = bool(page["after"] or page.get("terminal"))
        if (not current or offset not in (0,len(paths)) or (boundary and offset != 0)
                or [x["path"] for x in cards] != current[offset:]):
            raise ValueError("批次数据与整组链接不匹配")
        # A cached neighbouring group can be only the ten preview cards.
        # Discard that view before the first write and re-establish both bounds.
        top = page.get("newest") is True and page["before"] is None
        if not top and not page["before"] and not paths and not reselected:
            reselected = True
            window.verify(month,wait)
            window.select(month)
            continue
        if (not top and not page["before"]) or (newer and newer != page["before"]):
            raise ValueError("未见较新的相邻分组，不能确认月初始位置")
        newer = page["before"]
        if current[:len(paths)] != paths:
            raise ValueError("已入库链接发生变化")
        if len({identify(path)[0] for path in current}) != len(current):
            raise ValueError("同一分组出现重复编号")
        db_start = time.monotonic()
        delta = store.put(cards) if cards else 0
        db_ms = round((time.monotonic()-db_start)*1000)
        new += delta
        idle = idle + 1 if current == paths else 0
        paths = current
        emit(account=store.target["name"],month=month,batch=batch,loaded=len(paths),added=delta,before=page["before"],
             after=page["after"],elapsed=round(time.monotonic()-started,3),fields_read=len(cards),
             dom_ms=round(page["domMs"],1),read_ms=read_ms,db_ms=db_ms,prior_scroll_ms=scroll_ms)
        scroll_ms = 0
        if page["after"] or page.get("terminal"):
            bounds = (page["before"],page["after"],page.get("terminal"),paths)
            if previous == bounds:
                result = store.finish(paths)
                return dict(month=month,added=new,seconds=round(time.monotonic()-started,3),**result)
            previous = bounds
            continue
        if previous is not None:
            raise ValueError("相邻分组消失")
        if idle >= 5:
            raise NoEarlierGroup("连续等待无进展，未认定月末")
        if batch < limit:
            if pause.exists():
                raise ValueError("用户已请求暂停")
            scroll_start = time.monotonic()
            window.call("retry" if idle else "next",month,paths)
            scroll_ms = round((time.monotonic()-scroll_start)*1000)
    raise ValueError("达到批次上限，未认定月末")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--window",type=int,required=True)
    parser.add_argument("--tab",type=int,required=True)
    parser.add_argument("--months",nargs="+",required=True)
    parser.add_argument("--wait",type=float,default=1)
    parser.add_argument("--limit",type=int,default=80)
    args = parser.parse_args()
    if (not 1 <= args.wait <= 60 or not 1 <= args.limit <= 500 or
            not all(re.fullmatch(r"20\d\d-(0[1-9]|1[0-2])",m) for m in args.months)):
        parser.error("请检查月份、等待秒数或最大批次")
    pause = args.out/"PAUSE"
    window = None
    started = time.monotonic()
    for month in args.months:
        with MonthStore(args.out,args.source,month) as store:
            if pause.exists():
                raise ValueError("用户已请求暂停")
            if window is None:
                window = Window(args.window,args.tab,store.target)
                window.verify(month,args.wait)
                emit(verified=store.target["name"])
            elif store.target != window.target:
                raise ValueError("账号身份变化")
            result = capture(window,store,args.wait,args.limit,pause)
            emit(checked=result,run_seconds=round(time.monotonic()-started,3))


if __name__=="__main__":
    try:
        main()
    except (ValueError,subprocess.TimeoutExpired) as exc:
        message = "测试窗响应超时" if isinstance(exc,subprocess.TimeoutExpired) else str(exc)
        raise SystemExit("月度采集暂停，"+message) from None
