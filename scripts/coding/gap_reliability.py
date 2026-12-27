"""Paired, blinded repeat coding of the two reserved Douyin samples."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import gap_implicit as imp

ROOT = imp.OUT
OUT = ROOT / "独立复判"
BLIND = OUT / "盲判材料"
TEXT = BLIND / "文案.tsv"
B = BLIND / "B.txt"
BATCHES = [(ROOT, "检验", "冻结.json", "hashes"),
           (ROOT / "答案复核", "再检", "锁定.json", "files")]
SEED = 761292
N = 2 * imp.N


def read_lines(path, n):
    values = []
    lines = path.read_text(encoding="utf-8-sig").removesuffix("\n").split("\n")
    for no, line in enumerate(lines, 1):
        key, sep, text = line.partition("\t")
        if not sep or key != str(no) or not text.strip() or "\t" in text:
            raise ValueError(f"Invalid blind row {no} in {path.name}")
        values.append(text)
    if len(values) != n:
        raise ValueError(f"Expected {n} rows, got {len(values)}")
    return values


def original():
    frames = []
    for folder, stem, lock, key in BATCHES:
        src = folder / (stem + ".tsv")
        ref = json.loads((folder / lock).read_text())[key][src.name]
        if imp.g.digest(src) != ref:
            raise ValueError(f"Changed source {src.name}")
        frames.append(pd.DataFrame(dict(batch=stem, id=np.arange(1, imp.N + 1),
                                        caption=read_lines(src, imp.N))))
    return pd.concat(frames, ignore_index=True)


def mix(d):
    shuffled = d.iloc[np.random.default_rng(SEED).permutation(len(d))].copy()
    shuffled["blind"] = np.arange(1, len(d) + 1)
    return shuffled


def fingerprints():
    paths = [TEXT]
    for folder, stem, *_ in BATCHES:
        paths.extend([folder / (stem + ".tsv"), folder / (stem + "判读.txt"),
                      folder / "逐条对照.csv"])
    return {str(f.relative_to(ROOT)): imp.g.digest(f) for f in paths}


def snapshot(path, info):
    if path.exists():
        if json.loads(path.read_text()) != info:
            raise ValueError(f"Changed inputs for {path.name}")
        return
    with path.open("x", encoding="utf-8") as file:
        json.dump(info, file, ensure_ascii=False, indent=2)


def prepare():
    d = mix(original())
    BLIND.mkdir(parents=True, exist_ok=True)
    lock = OUT / "抽签.json"
    if B.exists() and not lock.exists():
        raise ValueError("Missing pre-coding lock")
    if not TEXT.exists() and not lock.exists():
        with TEXT.open("x", encoding="utf-8") as f:
            for r in d.itertuples():
                f.write(f"{r.blind}\t{r.caption}\n")
    if d.caption.tolist() != read_lines(TEXT, N):
        raise ValueError("Blind item alignment failed")
    snapshot(lock, dict(n=N, seed=SEED, hashes=fingerprints()))
    print(f"Checked {N} randomized captions in {TEXT}")
    return d


def seal():
    if not (OUT / "抽签.json").is_file() or not B.is_file():
        raise ValueError("Missing pre-coding lock or second coding file")
    shuffled = prepare()
    checksum = imp.g.digest(B)
    grades = imp.labels(B, N)
    if imp.g.digest(B) != checksum:
        raise ValueError("Second coding file changed while reading")
    snapshot(OUT / "复判封存.json", dict(n=N, B=checksum, source=imp.g.digest(OUT / "抽签.json")))
    shuffled["B"] = grades
    return shuffled.sort_index()


def escape_text(s):
    return s.str.replace(r"^(\s*[=+@-])", r"'\1", regex=True)


def paired():
    if not (OUT / "复判封存.json").exists():
        raise ValueError("Seal the second coding file first")
    d = seal()
    cols = ["id", "row", "video_id", "account", "month", "caption", "mark", "grade", "y"]
    frames = []
    for folder, stem, *_ in BATCHES:
        ref = pd.read_csv(folder / "逐条对照.csv", usecols=cols, dtype={"video_id": str},
                          keep_default_na=False).sort_values("id").reset_index(drop=True)
        raw = d[d.batch == stem].reset_index(drop=True)
        a = imp.labels(folder / (stem + "判读.txt"), imp.N)
        if (not ref.id.equals(raw.id) or not ref.caption.equals(escape_text(raw.caption))
                or not ref.mark.equals(raw.caption.str.contains(imp.MARK))
                or not np.array_equal(ref.grade, a) or not np.array_equal(ref.y, a > 0)):
            raise ValueError(f"First coding mismatch in {stem}")
        frames.append(ref[["row", "video_id", "account", "month", "mark"]].assign(A=a))
    d = pd.concat([d, pd.concat(frames, ignore_index=True)], axis=1)
    d["year"] = d.month.str[:4]
    strata = d.groupby(["batch", "account", "year"]).size()
    if (not d.video_id.is_unique or not d.row.is_unique or not d.caption.is_unique
            or len(strata) != 112 or not strata.eq(imp.PER_YEAR).all()
            or d.account.nunique() != 7 or d.year.nunique() != 8):
        raise ValueError("Duplicated item or unexpected sample strata")
    return d


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(den), np.nan), where=den > 0)


def metrics(table):
    """Accept one or many 3 by 3 count tables, with first pass in rows."""
    t = np.asarray(table, dtype=np.int64)
    if t.shape[-2:] != (3, 3) or (t < 0).any():
        raise ValueError("Expected nonnegative 3 by 3 counts")
    n = t.sum(axis=(-2, -1))
    expected = t.sum(axis=-1)[..., :, None] * t.sum(axis=-2)[..., None, :]
    dist = np.abs(np.subtract.outer(np.arange(3), np.arange(3)))
    change = np.not_equal.outer([0, 1, 1], [0, 1, 1])

    def kappa(cost):
        observed = (t * cost).sum(axis=(-2, -1))
        return 1 - ratio(n * observed, (expected * cost).sum(axis=(-2, -1)))

    both = t[..., 1:, 1:].sum(axis=(-2, -1))
    neither = t[..., 0, 0]
    only_a = t[..., 1:, 0].sum(axis=-1)
    only_b = t[..., 0, 1:].sum(axis=-1)
    mismatch = only_a + only_b
    level = t[..., 1, 2] + t[..., 2, 1]
    return {
        "样本量": n, "首轮有": both + only_a, "复判有": both + only_b,
        "均有": both, "均无": neither, "仅首轮有": only_a, "仅复判有": only_b,
        "有无分歧": mismatch, "0与1": t[..., 0, 1] + t[..., 1, 0],
        "0与2": t[..., 0, 2] + t[..., 2, 0], "1与2": level, "三级分歧": mismatch + level,
        "有无一致率": ratio(both + neither, n), "有无κ": kappa(change),
        "正类一致率": ratio(2 * both, 2 * both + mismatch),
        "负类一致率": ratio(2 * neither, 2 * neither + mismatch),
        "三级一致率": ratio(n - mismatch - level, n),
        "三级κ": kappa(dist > 0), "线性加权κ": kappa(dist),
    }


INTERVALS = ("有无一致率", "有无κ", "正类一致率", "负类一致率", "三级一致率", "三级κ", "线性加权κ")


def counts(d, reps=5000):
    """Resample caption pairs within the original batch/account/year strata."""
    rng = np.random.default_rng(SEED + 1)
    tables = {}
    code = d.mark.astype(int) * 9 + d.A * 3 + d.B
    for batch, part in d.groupby("batch", sort=False):
        values = np.zeros((1 + reps, 18), dtype=int)
        for _, group in part.groupby(["account", "year"]):
            cells = np.bincount(code.loc[group.index], minlength=18)
            values[0] += cells
            values[1:] += rng.multinomial(len(group), cells / len(group), size=reps)
        tables[batch] = values.reshape(-1, 2, 3, 3)
    return {"全部": sum(tables.values()), **tables}


def summarize(d, reps=5000):
    summaries, intervals, cross = [], [], []
    for batch, table in counts(d, reps).items():
        for name, t in [("全部", table.sum(axis=1)), ("无问号", table[:, 0]), ("有问号", table[:, 1])]:
            data = metrics(t)
            keys = {"批次": batch, "文案": name}
            summaries.append({**keys, **{k: arr[0] for k, arr in data.items()}})
            for key in INTERVALS:
                draws = data[key][1:]
                valid = draws[np.isfinite(draws)]
                lo, hi = np.quantile(valid, [.025, .975]) if len(valid) else (np.nan, np.nan)
                intervals.append(dict(**keys, 指标=key, 估计=data[key][0], 下限=lo, 上限=hi,
                                      有效次数=len(valid), 总次数=reps))
            for i, row in enumerate(t[0]):
                cross.append(dict(**keys, 首轮=i, 复判0=row[0], 复判1=row[1], 复判2=row[2]))
    return tuple(pd.DataFrame(x) for x in (summaries, intervals, cross))


def save(df, name):
    df.to_csv(OUT / (name + ".csv"), encoding="utf-8-sig", index=False, float_format="%.10g")


def listing(d):
    table = d[["blind", "batch", "id", "account", "month", "caption", "mark", "A", "B"]].copy()
    table["caption"] = escape_text(table.caption)
    table["mark"] = np.where(table.mark, "有", "无")
    table["差异"] = np.select([d.A.eq(d.B), d.A.gt(0).eq(d.B.gt(0))], ["一致", "仅等级"], "有无")
    table["方向"] = d.A.astype(str) + "→" + d.B.astype(str)
    table.columns = ["盲号", "原批次", "批内号", "媒体", "月份", "文案", "问号",
                     "首轮", "复判", "差异", "方向"]
    return table


def audit():
    d = paired()
    summary, intervals, cross = summarize(d)
    table = listing(d)
    save(table, "双轮对照")
    save(table[table.差异 != "一致"], "全部分歧")
    save(summary, "信度汇总")
    save(intervals, "信度区间")
    save(cross, "交叉表")
    print(summary.to_string(index=False))
    print(intervals.loc[intervals.批次 == "全部"].to_string(index=False))
    print(cross.loc[cross.批次 == "全部"].to_string(index=False))


def model_flags(d):
    # Read only the same model used for both batches, after B is sealed.
    frames = []
    for folder, stem, *_ in BATCHES:
        ref = pd.read_csv(folder / "逐条对照.csv", usecols=["id", "video_id", "语义加句式"],
                          dtype={"video_id": str}, keep_default_na=False)
        frames.append(ref.assign(batch=stem))
    joined = d.merge(pd.concat(frames), on=["batch", "id", "video_id"], how="left",
                     sort=False, validate="one_to_one")
    if not joined["语义加句式"].isin([0, 1]).all() or not np.array_equal(joined.blind, d.blind):
        raise ValueError("Model comparison misaligned")
    return joined["语义加句式"].to_numpy()


def annotate(rows, notes):
    expected = rows[(rows.问号 == "无") & (rows.差异 != "一致")]
    if (set(expected.盲号) != set(notes.盲号) or not notes.盲号.is_unique
            or notes.isna().any().any() or notes.eq("").any().any()):
        raise ValueError("Notes must cover every unmarked disagreement exactly once")
    detail = expected.merge(notes, on="盲号", how="left", validate="one_to_one")
    summary = detail.groupby(["差异", "分歧类型", "方向"]).size().unstack(fill_value=0)
    summary["合计"] = summary.sum(axis=1)
    return detail, summary.reset_index().sort_values(["差异", "合计"], ascending=[True, False])


def diagnose():
    d = paired()
    rows = listing(d)
    rows["固定模型判断有缺口"] = model_flags(d)
    notes = pd.read_csv(OUT / "分歧判读.tsv", sep="\t", keep_default_na=False)
    detail, summary = annotate(rows, notes)
    save(detail, "无问号分歧")
    save(summary, "无问号分歧类型")
    no_mark = rows[rows.问号 == "无"].copy()
    no_mark["两轮判断"] = np.select(
        [no_mark.首轮.gt(0) & no_mark.复判.gt(0), no_mark.首轮.gt(0), no_mark.复判.gt(0)],
        ["均有", "仅首轮有", "仅复判有"], "均无")
    check = pd.crosstab(no_mark.两轮判断, no_mark.固定模型判断有缺口)
    check = check.reindex(columns=[0, 1], fill_value=0).rename(columns={0: "模型无", 1: "模型有"})
    save(check.reset_index(), "无问号与原预测")
    save(no_mark[no_mark.两轮判断 != "均无"], "无问号至少一轮判有")
    print(summary.to_string(index=False))
    print(check.to_string())


if __name__ == "__main__":
    actions = {"prepare": prepare, "seal": seal, "audit": audit, "diagnose": diagnose}
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=actions)
    actions[parser.parse_args().action]()
