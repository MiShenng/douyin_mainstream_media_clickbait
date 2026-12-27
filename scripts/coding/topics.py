"""Fit one LDA across all months. Topic labels are local to one trained model."""
import csv
import json
import logging
import math
import random
import re
from pathlib import Path
from typing import Sequence

import jieba
import numpy as np
import sklearn
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer
from threadpoolctl import threadpool_limits


STOPWORDS = frozenset("""我们 他们 你们 自己 什么 一个 这次 这样 那些 这些 这个 那个
已经 可以 还有 就是 因为 所以 进行 其中 目前 现场 视频 抖音 来源 记者 编辑
发布 近日 今天 昨天 明天 一起 关注 转发 点赞 网友 表示 看看 一幕""".split())
TOKEN = re.compile(r"[\u3400-\u9fff]{2,}|[a-z]{2,}")
MAX_DOCS = 50_000
BATCH = 2048


def _tokens(text):
    for token in jieba.cut(text, HMM=False):
        if token not in STOPWORDS and TOKEN.fullmatch(token):
            yield token


def _matrix(texts, indices):
    vectorizer = CountVectorizer(tokenizer=_tokens, token_pattern=None, max_features=20_000,
                                 min_df=2 if len(indices) >= 100 else 1)
    try:
        x = vectorizer.fit_transform(texts[i] for i in indices)
    except ValueError as exc:
        if "empty vocabulary" in str(exc) or "After pruning" in str(exc):
            return None, None
        raise
    return vectorizer, x[x.getnnz(axis=1) > 0]


def _model(k, seed):
    return LatentDirichletAllocation(n_components=k, random_state=seed, n_jobs=1,
                                    learning_method="online", max_iter=5,
                                    max_doc_update_iter=25, batch_size=1024)


def _compare(texts, indices, candidates, seed):
    # Hold out whole distinct captions, so identical reposts never leak across folds.
    sample = indices[:12_000]
    unique = list(dict.fromkeys(texts[i] for i in sample))
    random.Random(seed).shuffle(unique)
    held = set(unique[:max(1, len(unique) // 5)])
    train = [i for i in sample if texts[i] not in held]
    valid = [i for i in sample if texts[i] in held]
    vec, x = _matrix(texts, train)
    split = {"train_rows": len(train), "validation_rows": len(valid)}
    if x is None:
        return [], split
    v = vec.transform(texts[i] for i in valid)
    v = v[v.getnnz(axis=1) > 0]
    split.update(train_usable=x.shape[0], validation_usable=v.shape[0], vocabulary=x.shape[1])
    scores = []
    for k in candidates:
        if k > min(x.shape) or v.shape[0] == 0:
            continue
        # sklearn.score is the approximate log likelihood (variational lower bound).
        ll = float(_model(k, seed).fit(x).score(v))
        log_ppl = -ll / float(v.sum())
        scores.append((k, math.exp(log_ppl) if log_ppl < 709 else float("inf"), ll))
    return scores, split


def _write_csv(path, header, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(header)
        writer.writerows(rows)


@threadpool_limits.wrap(limits=1)
def fit_topics(texts: Sequence[str], out: Path, *, k=25, seed=42, candidates=None):
    """Return one topic ID and max posterior share per input row, or '' and None."""
    candidates = sorted(set(candidates or []))
    if any(type(n) is not int or n < 2 for n in [k, *candidates]):
        raise ValueError("主题数必须为至少 2 的整数")
    jieba.setLogLevel(logging.WARNING)
    indices = random.Random(seed).sample(range(len(texts)), min(len(texts), MAX_DOCS))
    codes, probabilities = [""] * len(texts), [None] * len(texts)
    scores, keywords, examples = [], [], []
    meta = dict(seed=seed, n=len(texts), train_sample=len(indices), candidates=candidates,
                sklearn=sklearn.__version__, jieba=jieba.__version__,
                selection="min_validation_perplexity" if candidates else "fixed",
                status="skipped", k=None)

    def finish(reason):
        meta.update(reason=reason, classified=sum(bool(c) for c in codes))
        _write_csv(out / "topic_keywords.csv", ["topic", "n", "keywords"], keywords)
        _write_csv(out / "topic_examples.csv", ["topic", "row_number", "text", "probability"], examples)
        _write_csv(out / "topic_comparison.csv", ["k", "perplexity", "log_likelihood", "selected"],
                   [(n, p, ll, int(n == meta["k"])) for n, p, ll in scores])
        (out / "topic_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2),
                                             encoding="utf-8")
        return codes, probabilities

    if candidates:
        scores, meta["split"] = _compare(texts, indices, candidates, seed)
        if not scores:
            return finish("候选主题数均不可用，检查训练集大小、词表及验证集覆盖")
        k = max(scores, key=lambda s: s[2])[0]
    vec, x = _matrix(texts, indices)
    if x is None or min(x.shape) < k:
        return finish(f"训练集的有效文案或词项不足 {k} 个")
    model = _model(k, seed).fit(x)
    vocab = vec.get_feature_names_out()
    meta.update(status="ok", k=k, train_usable=x.shape[0], vocabulary=x.shape[1],
                min_df=vec.min_df, model=model.get_params())
    labels = [f"T{j + 1:02d}" for j in range(k)]
    counts, samples = [0] * k, [[] for _ in labels]
    rng = random.Random(seed)
    for start in range(0, len(texts), BATCH):
        batch = vec.transform(texts[start:start + BATCH])
        valid = np.flatnonzero(batch.getnnz(axis=1))
        if not valid.size:
            continue
        posterior = model.transform(batch[valid])
        for offset, dist in zip(valid, posterior):
            i, j = start + int(offset), int(dist.argmax())
            codes[i], probabilities[i] = labels[j], float(dist[j])
            counts[j] += 1
            # Uniform reservoir per topic, bounded even for millions of documents.
            if counts[j] <= 50:
                samples[j].append(i)
            else:
                pos = rng.randrange(counts[j])
                if pos < 50:
                    samples[j][pos] = i
    for j, label in enumerate(labels):
        terms = vocab[np.argsort(-model.components_[j])[:20]]
        keywords.append((label, counts[j], " ".join(terms)))
        for i in sorted(samples[j]):
            text = texts[i]
            if text.lstrip().startswith(("=", "+", "-", "@")):
                text = "'" + text
            examples.append((label, i + 1, text, probabilities[i]))
    return finish("")
