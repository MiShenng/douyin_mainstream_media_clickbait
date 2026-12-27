"""Offline comparison on the frozen People's Daily captions and their LDA labels."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import random
import tempfile

for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
    os.environ[key] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["LOKY_MAX_CPU_COUNT"] = "4"
os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "dy-mpl"))
os.environ.setdefault("NUMBA_CACHE_DIR", str(Path(tempfile.gettempdir()) / "dy-numba"))

import numpy as np

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "results/人民日报_最终核验/videos.csv"
OUT = ROOT / "results/人民日报_BERTopic比较"
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / "bge"
SEED = 42
K = 25
N_EVAL = 240


def fingerprint():
    return hashlib.sha256(SOURCE.read_bytes()).hexdigest()


def verify_source():
    if fingerprint() != SOURCE_SHA:
        raise ValueError("源文案已更新，请重跑")
    return SOURCE_SHA


SOURCE_SHA = None


def records(path=SOURCE):
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows or len({r["video_id"] for r in rows}) != len(rows):
        raise ValueError("视频 ID 缺失或重复")
    if any(not r["video_id"] or not r["text"].strip() or r["account"] != "人民日报" for r in rows):
        raise ValueError("请核对人民日报文案和视频 ID")
    return rows


def write_csv(name, header, rows, sep=","):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=sep)
        writer.writerow(header)
        writer.writerows(rows)


def blind_indices(rows, n=N_EVAL):
    unique = {}
    for idx, r in enumerate(rows):
        unique.setdefault(r["text"], idx)
    return random.Random(SEED).sample(list(unique.values()), n)


def sample(rows):
    write_csv("blind.tsv", ["id", "text"],
              ((i, " ".join(rows[j]["text"].split()))
               for i, j in enumerate(blind_indices(rows), 1)), "\t")


def encode(rows, model_path):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    docs = [r["text"] for r in rows]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True, use_safetensors=True)
    model.eval()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.to(device)
    print("Embedding", len(docs), device, flush=True)
    order = sorted(range(len(docs)), key=lambda i: len(docs[i]))
    vectors = np.empty((len(docs), model.config.hidden_size), dtype=np.float32)
    with torch.inference_mode():
        for start in range(0, len(docs), 64):
            ids = order[start:start + 64]
            batch = tokenizer([docs[i] for i in ids], padding=True, truncation=True,
                              max_length=512, return_tensors="pt").to(device)
            cls = model(**batch).last_hidden_state[:, 0, :]
            vectors[ids] = torch.nn.functional.normalize(cls, dim=1).cpu().numpy()
            if start % 1280 == 0:
                print("Encoded", start + len(ids), flush=True)
    if not np.isfinite(vectors).all():
        raise ValueError("非有限向量")
    np.savez_compressed(OUT / "bge.npz", vectors=vectors,
                        source=verify_source(), device=device)
    print("Stored embeddings", vectors.shape, flush=True)



def embeddings(rows):
    with np.load(OUT / "bge.npz") as bundle:
        if bundle["source"].item() != verify_source():
            raise ValueError("数据已变化，请重新编码")
        vectors = bundle["vectors"]
    if len(vectors) != len(rows) or not np.allclose(np.linalg.norm(vectors, axis=1), 1, atol=1e-4):
        raise ValueError("文案与语义向量不匹配")
    return vectors


def validate_words(words):
    import re
    if not words or any(not re.search(r"[\u3400-\u9fff]", "".join(w)) for w in words.values()):
        raise ValueError("发现缺少中文词的主题，请核对 BERTopic 语言和分词")


def fit(rows):
    import logging
    import jieba
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from hdbscan import HDBSCAN
    from sklearn.cluster import KMeans
    from sklearn.feature_extraction.text import CountVectorizer
    from threadpoolctl import threadpool_limits
    from umap import UMAP
    from topics import _tokens

    jieba.setLogLevel(logging.WARNING)
    vectors = embeddings(rows)
    docs = [r["text"] for r in rows]
    kwargs = dict(language="chinese", verbose=True, calculate_probabilities=False)
    def bow():
        return CountVectorizer(tokenizer=_tokens, token_pattern=None, max_features=20000)
    def save(model, name, original=None):
        labels = np.asarray(model.topics_, dtype=np.int64)
        unique, counts = np.unique(labels[labels >= 0], return_counts=True)
        if name != "auto" and len(unique) != K:
            raise ValueError(f"{name} 实际分为 {len(unique)} 组")
        words = {int(i): [word for word, _ in model.get_topic(int(i)) if word] for i in unique}
        validate_words(words)
        if original is not None and not np.array_equal(original < 0, labels < 0):
            raise ValueError("归并前后离群行不一致")
        np.savez(OUT / f"{name}.npz", labels=labels, words=json.dumps(words, ensure_ascii=False),
                 source=verify_source())
        print(name, "topics", len(unique), "max", counts.max(), "excluded", sum(labels < 0), flush=True)
        return labels

    with threadpool_limits(limits=1):
        fixed = BERTopic(umap_model=BaseDimensionalityReduction(),
                         hdbscan_model=KMeans(n_clusters=K, n_init=10, random_state=SEED),
                         vectorizer_model=bow(), **kwargs)
        fixed.fit_transform(docs, embeddings=vectors)
        save(fixed, "fixed")
        auto = BERTopic(
            umap_model=UMAP(n_components=5, n_neighbors=15, min_dist=0.0, metric="cosine",
                            random_state=SEED, n_jobs=1),
            hdbscan_model=HDBSCAN(min_cluster_size=40, min_samples=5, metric="euclidean",
                                  cluster_selection_method="eom", core_dist_n_jobs=1),
            vectorizer_model=bow(), **kwargs)
        auto.fit_transform(docs, embeddings=vectors)
        raw = save(auto, "auto")
        # BERTopic includes the outlier bucket in its requested topic count.
        auto.reduce_topics(docs, nr_topics=K + int(np.any(raw == -1)))
        save(auto, "merged", original=raw)



NAMES = {"lda": "LDA-25", "fixed": "BERTopic-KMeans-25",
         "auto": "BERTopic-自动", "merged": "BERTopic-归并25"}
PREFIX = {"lda": "T", "fixed": "B", "auto": "A", "merged": "R"}
ISSUES = dict(zip("ABCDEFGHIJKLMZ", [
    "国内党政", "外交与国际", "国防军事", "犯罪司法与执法", "事故灾害救援与安全", "医疗健康与疫情",
    "科技航天与工业技术", "教育校园", "竞技体育", "历史与纪念", "社会生活与善举",
    "经济民生与公共服务", "文化自然与动物", "无法判断"], strict=True))


def code(key, value):
    return f"{PREFIX[key]}{value + 1:02d}" if value >= 0 else ""


def read_labels(rows):
    labels = {"lda": np.array([int(r["topic"][1:]) - 1 if r["topic"] else -1 for r in rows])}
    with SOURCE.with_name("topic_keywords.csv").open(encoding="utf-8-sig", newline="") as f:
        keywords = {"lda": {str(int(r["topic"][1:]) - 1): r["keywords"].split()[:10]
                            for r in csv.DictReader(f)}}
    for key in ("fixed", "auto", "merged"):
        with np.load(OUT / f"{key}.npz") as data:
            if str(data["source"]) != verify_source():
                raise ValueError("主题与文案版本不符")
            labels[key] = data["labels"]
            keywords[key] = json.loads(str(data["words"]))
            validate_words(keywords[key])
    for key, lab in labels.items():
        if len(lab) != len(rows) or set(map(str, lab[lab >= 0])) != set(keywords[key]):
            raise ValueError(f"标签和关键词不匹配 {key}")
    if not np.array_equal(labels["auto"] < 0, labels["merged"] < 0):
        raise ValueError("归并前后离群行有变化")
    return labels, keywords


def read_blind(rows):
    path = OUT / "blind.tsv"
    with (OUT / "blind_labels.json").open(encoding="utf8") as f:
        audit = json.load(f)
    if audit["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest():
        raise ValueError("请重新盲评更新的文案")
    ids = np.array(blind_indices(rows))
    with path.open(encoding="utf-8-sig", newline="") as f:
        lines = list(csv.DictReader(f, delimiter="\t"))
    for i, (row, j) in enumerate(zip(lines, ids, strict=True), 1):
        if int(row["id"]) != i or row["text"] != " ".join(rows[j]["text"].split()):
            raise ValueError(f"盲评第{i}条已变化")
    a, b = (np.array(list(audit[key])) for key in ["first", "second"])
    if len(a) != len(ids) or len(b) != len(ids) or not (set(a) | set(b)) <= set(ISSUES):
        raise ValueError("盲评编码异常")
    return ids, a, b


def pairs(reference, labels):
    """Missing assignments are never evidence that two stories share a topic."""
    u, v = np.triu_indices(len(reference), 1)
    same = reference[u] == reference[v]
    linked = (labels[u] == labels[v]) & (labels[u] >= 0)
    return same, linked


def metrics(reference, labels):
    from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score
    same, linked = pairs(reference, labels)
    hit = int(np.sum(same & linked))
    classified = labels >= 0
    groups = np.where(classified, labels, -np.arange(len(labels)) - 1)
    return [len(reference), int(classified.sum()), int(linked.sum()), int(same.sum()), hit,
            hit / linked.sum() if linked.any() else None, hit / same.sum() if same.any() else None,
            2 * hit / (linked.sum() + same.sum()) if linked.any() or same.any() else None,
            adjusted_mutual_info_score(reference, groups), adjusted_rand_score(reference, groups)]


def match_stats(reference, labels):
    stats = []
    for char in sorted(set(reference)):
        group = labels[reference == char]
        valid = group[group >= 0]
        counts = np.bincount(valid) if len(valid) else np.array([])
        best = int(counts.argmax()) if len(counts) else -1
        n = int(counts[best]) if best >= 0 else 0
        denom = int((labels == best).sum()) if best >= 0 else 0
        stats.append((ISSUES[char], len(group), len(valid), best, n, denom))
    return stats


def rate(values, subset):
    return float(values[subset].mean()) if subset.any() else None


def entropy(cluster):
    counts = np.bincount(cluster[cluster >= 0])
    if counts.sum() == 0:
        return None
    p = counts[counts > 0] / counts.sum()
    return float(-p @ np.log2(p))


def evaluate(rows):
    from collections import Counter
    from sklearn.metrics import cohen_kappa_score
    labels, keywords = read_labels(rows)
    idx, a, b = read_blind(rows)
    ok = (a == b) & (a != "Z")
    gold = np.where(ok, a, "")
    wide = np.array([int(r["clickbait"]) for r in rows])
    strict = np.array([int(r["strict"]) for r in rows])
    months = np.array([r["month"] for r in rows])
    print("Blind", int((a == b).sum()), "clear", ok.sum(), "kappa", cohen_kappa_score(a, b),
          Counter(gold[ok]), flush=True)
    def codes(j):
        return [code(key, lab[j]) for key, lab in labels.items()]
    write_csv("逐条分组.csv", ["行", "视频ID", "月份", "清洗文案", "宽口径", "严格口径", *NAMES.values()],
              ((j + 1, r["video_id"], months[j], r["text"], wide[j], strict[j], *codes(j))
               for j, r in enumerate(rows)))
    write_csv("盲判核对.csv", ["序号", "行", "清洗文案", "AI第一轮", "AI第二轮", "一致且可判议题",
                              *NAMES.values()],
              ((i + 1, j + 1, rows[j]["text"], ISSUES[a[i]], ISSUES[b[i]], ISSUES.get(gold[i], ""),
                *codes(j)) for i, j in enumerate(idx)))
    new_sheet = OUT / "人工盲评.csv"
    if not new_sheet.exists():
        with new_sheet.open("x", newline="", encoding="utf-8-sig") as f:
            sheet = csv.writer(f)
            sheet.writerow(["序号", "清洗文案", "人工主议题", "备注"])
            sheet.writerows((i, rows[j]["text"], "", "") for i, j in enumerate(idx, 1))
    quality = []
    shared = np.logical_and.reduce([lab[idx] >= 0 for lab in labels.values()])
    check = []
    for scope, ref, use in [("一致可判", a, ok), ("四者共同覆盖", a, ok & shared),
                            ("第一轮可判", a, a != "Z"), ("第二轮可判", b, b != "Z")]:
        for key, lab in labels.items():
            values = metrics(ref[use], lab[idx[use]])
            quality.append([scope, NAMES[key], *values])
            if scope == "一致可判":
                for name, count, used, best, n, denom in match_stats(ref[use], lab[idx[use]]):
                    check.append([NAMES[key], name, count, used, code(key, best), n, denom])
    write_csv("议题分组评价.csv", ["样本", "模型", "样本量", "已归组", "同组对数", "同议题对数",
                               "同组且同议题对数", "同组精确率", "同议题召回率", "成对F1", "AMI", "ARI"], quality)
    write_csv("分议题核对.csv", ["模型", "参照议题", "样本数", "已分组条数", "最集中组",
                              "该议题落入该组条数", "该组抽查总条数"], check)
    summary, topics, monthly = [], [], []
    for key, lab in labels.items():
        keep = lab >= 0
        count = np.bincount(lab[keep])
        summary.append([NAMES[key], len(count), len(rows), keep.sum(), (~keep).sum(), keep.mean(),
                        count.max(), count.max() / keep.sum(), rate(wide, keep), rate(wide, ~keep),
                        rate(strict, keep), rate(strict, ~keep)])
        for c, n in enumerate(count):
            mask = lab == c
            sample_ids = random.Random(SEED + c).sample(list(np.flatnonzero(mask)), min(3, n))
            topics.append([NAMES[key], code(key, c), n, rate(wide, mask), rate(strict, mask),
                           " ".join(keywords[key][str(c)]), *[rows[i]["text"] for i in sample_ids]])
        for m in sorted(set(months)):
            mask = months == m
            monthly.append([NAMES[key], m, mask.sum(), (mask & keep).sum(), rate(keep, mask),
                            rate(wide, mask & keep), rate(wide, mask & ~keep),
                            entropy(lab[mask & (wide == 1)]), entropy(lab[mask & (strict == 1)])])
    write_csv("全量覆盖与命中.csv", ["模型", "组数", "文案数", "归组数", "未归组数", "覆盖率", "最大组",
                                "最大组占已分组", "归组宽", "未归组宽", "归组严格", "未归组严格"], summary)
    write_csv("主题与样例.csv", ["模型", "组号", "条数", "宽命中率", "严格命中率", "主题词", "随机例1",
                             "随机例2", "随机例3"], topics)
    write_csv("分月核对.csv", ["模型", "月份", "文案数", "归组数", "覆盖率", "归组宽", "未归组宽",
                            "宽口径熵_比特", "严口径熵_比特"], monthly)
    print("Completed", len(rows), "rows")



def stability(rows):
    from sklearn.cluster import KMeans
    from sklearn.metrics import adjusted_rand_score
    from threadpoolctl import threadpool_limits
    from topics import fit_topics

    original, _ = read_labels(rows)
    idx, a, b = read_blind(rows)
    ok = (a == b) & (a != "Z")
    docs = [r["text"] for r in rows]
    vectors = embeddings(rows)
    month = np.array([r["month"] for r in rows])
    wide = np.array([int(r["clickbait"]) for r in rows], dtype=bool)
    strict = np.array([int(r["strict"]) for r in rows], dtype=bool)

    def series(x, use):
        return np.array([entropy(x[(month == m) & use]) for m in sorted(set(month))], dtype=float)

    def correlate(x, y):
        take = np.isfinite(x) & np.isfinite(y)
        return np.corrcoef(x[take], y[take])[0, 1] if take.sum() >= 2 else None

    result = []
    for seed in (42, 43, 44):
        with tempfile.TemporaryDirectory() as tmp:
            lda, _ = fit_topics(docs, Path(tmp), k=K, seed=seed)
        # KMeans labels define the entire fixed BERTopic partition before frequency renumbering.
        with threadpool_limits(limits=1):
            fixed = KMeans(n_clusters=K, n_init=10, random_state=seed).fit_predict(vectors)
        runs = {"lda": np.array([int(l[1:]) - 1 if l else -1 for l in lda]), "fixed": fixed}
        for key, lab in runs.items():
            ref = original[key]
            shared = (ref >= 0) & (lab >= 0)
            score = adjusted_rand_score(ref[shared], lab[shared])
            if seed == SEED and (not np.isclose(score, 1) or not np.array_equal(lab < 0, ref < 0)):
                raise ValueError(f"未能复现原有分组 {key}: ARI={score}")
            stat = metrics(a[ok], lab[idx[ok]])
            result.append([NAMES[key], seed, *stat[5:9], score,
                           *[correlate(series(lab, f), series(ref, f)) for f in (wide, strict)]])
            print(NAMES[key], seed, "F1/AMI/ARI vs seed 42", stat[7], stat[8], score, flush=True)
    write_csv("重复运行.csv", ["模型", "种子", "成对精确率", "成对召回率", "成对F1", "AMI",
                          "与原分组ARI_共同覆盖", "与原宽口径月熵相关", "与原严口径月熵相关"], result)


def main():
    global SOURCE_SHA
    SOURCE_SHA = fingerprint()
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["sample", "encode", "fit", "evaluate", "stability"])
    cli.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    args = cli.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = records()
    if args.step == "sample":
        sample(rows)
    elif args.step == "encode":
        encode(rows, args.model)
    elif args.step == "fit":
        fit(rows)
    elif args.step == "evaluate":
        evaluate(rows)
    elif args.step == "stability":
        stability(rows)


if __name__ == "__main__":
    main()
