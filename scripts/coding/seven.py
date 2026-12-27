import os
"""Reproduce the fixed 2019–25 panel from the read-only central media release."""
import csv
import hashlib
import json
import random
import re
import sqlite3
from pathlib import Path

import pandas as pd

from clean import METRICS, clean_text
from features import Detector, FEATURES, PUNCT

ROOT = Path(__file__).resolve().parent
COLLECTOR = Path(os.getenv("DOUYIN_COLLECTOR_DIR", "data/raw/douyin-media-collector"))
DB = COLLECTOR / "中央七家_清洗_20261227/data/clean/central.sqlite"
OUT = ROOT / "results/中央七家_2019-2025"
MONTHS = pd.period_range("2019-01", "2025-12", freq="M").astype(str)
SEED = 42


def save(d, name):
    d.to_csv(OUT / name, index=False, encoding="utf-8-sig")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def draw(d):
    rng = random.Random(SEED)
    chosen = []
    for _, part in d.groupby(["account", "month"], sort=True):
        chosen.extend(rng.sample(sorted(part.index), min(len(part), 2)))
    rng.shuffle(chosen)
    s = d.loc[chosen, ["video_id", "title_clean"]].copy()
    s.insert(0, "id", range(1, len(s)+1))
    return s


def hubei():
    old = COLLECTOR / "抖音客户端_湖北日报全量/网页测速后_1831/月度覆盖.csv"
    fresh = COLLECTOR / "抖音媒体队列_网页分月版/单窗续采/17_湖北日报"
    cov = pd.read_csv(old, dtype=str, keep_default_na=False).set_index("month").loc[MONTHS]
    for month in cov.index[cov.status != "已核"]:
        path = fresh / (month + ".checked.json")
        if path.exists():
            check = json.loads(path.read_text())
            with (fresh / (month+".csv")).open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            if not (month == check["month"] and len(rows) == check["video"] ==
                    len({r["video_id"] for r in rows}) and
                    all(r["account"] == "湖北日报" and r["group_month"] == month for r in rows)):
                raise ValueError(month)
            cov.loc[month, ["status", "videos", "evidence"]] = ["补采已核", str(len(rows)), str(path)]
    save(cov.rename_axis("month").reset_index()[["month","status","videos","evidence"]], "湖北日报覆盖.csv")


def detect(texts):
    detector = Detector()
    flags = pd.DataFrame.from_records(map(detector.detect, texts))
    flags["other5"] = flags[sorted(set(FEATURES)-PUNCT-{"pronoun"})].max(axis=1)
    return flags


def main():
    with sqlite3.connect(DB.as_uri() + "?mode=ro", uri=True) as c:
        a = pd.read_sql_query("""SELECT sample_status, count(*) n, count(distinct video_id) ids,
                sum(in_2019_2025) in_window FROM media GROUP BY sample_status""", c)
        aggs = ", ".join(f"count(nullif({k},'')) AS {k}" for k in METRICS)
        q = pd.read_sql_query(f"""SELECT account, count(*) n, count(distinct video_id) ids,
                count(display_value) card_values, {aggs}
                FROM media WHERE in_2019_2025=1 AND sample_status='keep' GROUP BY account""", c)
        d = pd.read_sql_query("""SELECT video_id,account,analysis_month AS month,month_source,
                proxy_boundary,month_disagrees,title_clean,title_length,display_value,display_type,
                profile_count_raw,substr(retrieved_at,1,10) AS collected, sample_status
                FROM media WHERE in_2019_2025=1 AND sample_status IN ('keep','topic_only_guess')
                ORDER BY account,analysis_month,video_id""", c)
    if not d.video_id.is_unique or not d.video_id.str.fullmatch(r"\d{19}").all():
        raise ValueError("Invalid IDs")
    keep = d.sample_status.eq("keep")
    sizes = d[keep].groupby(["account","month"]).size().unstack()
    if sizes.shape != (7,84) or sizes.isna().any().any() or list(sizes.columns) != list(MONTHS):
        raise ValueError("Panel coverage changed")
    if not d.title_clean.str.len().eq(d.title_length).all() or d.title_clean.str.contains(r"[\t\r\n]").any():
        raise ValueError("Check normalization")
    d["nul_removed"] = d.title_clean.str.count("\x00")
    d["title_clean"] = d.title_clean.str.replace("\x00","",regex=False)
    d["title_length"] = d.title_clean.str.len()
    d["like_display"] = d.display_value.where(d.display_type.isin(["integer","scaled"])).astype("Int64")
    if d.like_display.dropna().lt(0).any():
        raise ValueError("Negative count")
    d["hashtag"] = d.title_clean.str.contains("#").astype(int)
    d["time_proxy"] = d.month_source.eq("id_proxy").astype(int)
    d["scaled"] = d.display_type.eq("scaled").astype(int)
    s = draw(d[keep])
    OUT.mkdir(exist_ok=True, parents=True)
    blind = OUT / "blind.tsv"
    data = "".join(f"{i}\t{t}\n" for i,t in zip(s.id, s.title_clean))
    if blind.exists() and blind.read_text() != data:
        raise ValueError("Blind sample changed. Use a new output directory.")
    if blind.exists():
        previous = pd.read_csv(OUT/"盲样索引.csv",dtype={"video_id":str})
        if not previous.video_id.tolist() == s.video_id.tolist():
            raise ValueError("IDs changed. Use a new output directory.")
    else:
        blind.write_text(data, encoding="utf-8")
    save(s[["id","video_id"]], "盲样索引.csv")
    save(a, "筛选.csv")
    save(q, "字段核验.csv")
    print(a, q, "Blind:", len(s), digest(blind), flush=True)
    hubei()
    texts = d.title_clean.map(clean_text)
    d["usable_old"] = texts.str.contains(r"\w").astype(int)
    flags = detect(texts)
    d = pd.concat([d, flags], axis=1)
    # Only the TSV with blinded IDs is sent to coders. Escape spreadsheet formulas on export.
    d["escaped"] = d.title_clean.str.match(r"^[=+@-]").astype(int)
    d.loc[d.escaped.eq(1), "title_clean"] = "'" + d.loc[d.escaped.eq(1), "title_clean"]
    save(d.drop(columns="display_value"), "文案与九类特征.csv")
    cols = list(FEATURES)+["clickbait","strict","other5"]
    print(d[keep].groupby("account")[cols+["usable_old"]].sum().to_string(), flush=True)
    manifest = {f.name: digest(f) for f in (DB, ROOT/"features.py", ROOT/"rules.json",
                ROOT/"clean.py", ROOT/"seven.py", blind, OUT/"盲样索引.csv", OUT/"文案与九类特征.csv")}
    (OUT/"校验.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
