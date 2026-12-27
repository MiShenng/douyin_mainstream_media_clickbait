"""Use only text for the offline topic model and out-of-fold semantic predictions."""
import argparse
import json
import logging
import hashlib

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from clean import clean_text
from compare_topics import DEFAULT_MODEL
from seven import digest, save, OUT, SEED


def read_data():
    paths = ("文案与九类特征.csv", "blind.tsv", "盲样索引.csv")
    manifest = json.loads((OUT/"校验.json").read_text())
    for name in paths:
        if digest(OUT/name) != manifest[name]:
            raise ValueError(f"Input changed: {name}")
    d = pd.read_csv(OUT/paths[0], dtype={"video_id":str},keep_default_na=False,low_memory=False)
    d = d.loc[d.sample_status=="keep"].reset_index(drop=True)
    mask = d.escaped.eq(1)
    d.loc[mask, "title_clean"] = d.loc[mask, "title_clean"].str[1:]
    assert d.video_id.is_unique and d.title_clean.str.len().eq(d.title_length).all()
    d["text"] = d.title_clean.map(lambda t: clean_text(t) or t)
    return d


def encode(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer
    torch.set_num_threads(4)
    torch.manual_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(DEFAULT_MODEL, local_files_only=True)
    model = AutoModel.from_pretrained(DEFAULT_MODEL, local_files_only=True, use_safetensors=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model.eval().to(device)
    print("BGE", device, len(texts), "max chars", max(map(len, texts)), flush=True)
    v = np.empty((len(texts), model.config.hidden_size), dtype=np.float32)
    order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
    with torch.inference_mode():
        for k in range(0, len(order), 128):
            ix = order[k:k+128]
            batch = tokenizer([texts[i] for i in ix], padding=True, pad_to_multiple_of=8,
                              truncation=True, max_length=512, return_tensors="pt").to(device)
            cls = model(**batch).last_hidden_state[:,0,:]
            v[ix] = torch.nn.functional.normalize(cls, dim=1).cpu().numpy()
            if k%8192==0:
                print("Encoded", k+len(ix), flush=True)
    if not np.isfinite(v).all():
        raise ValueError("Nonfinite embeddings")
    return v


def fingerprint(d):
    h = hashlib.sha256(digest(DEFAULT_MODEL/"model.safetensors").encode())
    for vid, text in zip(d.video_id,d.text):
        h.update(f"{vid}\t{text}\n".encode())
    return h.hexdigest()


def get_vectors(d):
    with np.load(OUT/"BGE.npz") as data:
        if data["source"].item()!=fingerprint(d):
            raise ValueError("Embedding row order changed")
        v = data["vectors"]
    if len(v)!=len(d) or not np.isfinite(v).all():
        raise ValueError("Invalid array")
    return v


def topics(d):
    import jieba
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.feature_extraction.text import CountVectorizer
    from topics import _tokens
    jieba.setLogLevel(logging.WARNING)
    cache = OUT/"BGE.npz"
    if cache.exists():
        v = get_vectors(d)
    else:
        codes, docs = pd.factorize(d.text)
        v = encode(docs.tolist())[codes]
        np.savez(cache, vectors=v, source=fingerprint(d))
    model = BERTopic(umap_model=BaseDimensionalityReduction(), language="chinese",
                     hdbscan_model=MiniBatchKMeans(n_clusters=25, n_init=10, random_state=SEED,
                                                    batch_size=2048),
                     vectorizer_model=CountVectorizer(tokenizer=_tokens, token_pattern=None,
                                                       max_features=20000))
    with threadpool_limits(limits=2):
        labels, _ = model.fit_transform(d.text.tolist(), embeddings=v)
    if len(set(labels)) != 25 or min(labels)<0:
        raise ValueError("Incomplete topic assignments")
    d["topic"] = ["T%02d" % (i+1) for i in labels]
    save(d[["video_id","topic"]], "议题组.csv")
    summary = []
    for i in sorted(set(labels)):
        name = "T%02d" % (i+1)
        sub = d.loc[d.topic==name]
        words = " ".join(w for w, _ in model.get_topic(i) if w)
        summary.append((name,len(sub),words,*sub.video_id.sample(3,random_state=SEED)))
    save(pd.DataFrame(summary,columns=["topic","n","keywords","id1","id2","id3"]), "议题词.csv")
    print("Topic assignment complete", d.topic.value_counts().to_dict(),flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["topics","validate"])
    stage = parser.parse_args().stage
    d = read_data()
    if stage == "topics":
        topics(d)
    else:
        from seven_validate import validate
        validate(d)


if __name__ == "__main__":
    main()
