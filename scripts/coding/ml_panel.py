import os
"""Create the expanded, immutable analysis frame and a blinded supplement."""
import json
import sqlite3
import unicodedata
import re

import numpy as np
import pandas as pd

from seven import DB, COLLECTOR, ROOT, digest, detect
from clean import clean_text
from seven_models import read_data, get_vectors, encode
from seven_validate import sample

LABELS = ROOT / "results/七家机器学习_201901-202611"
OUT = COLLECTOR.parent / LABELS.name
DATES = ("2019-01", "2026-11")
SEED = 2712


def save(table, name):
    table.to_csv(OUT / name,index=False,encoding="utf-8-sig",float_format="%.8g")


def normalize(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFKC", text)).lower()


def frame():
    with sqlite3.connect(DB.as_uri()+"?mode=ro",uri=True) as con:
        con.execute("PRAGMA temp_store = MEMORY")
        d = pd.read_sql_query("""SELECT video_id, account, analysis_month month, title_clean title,
            month_source, proxy_boundary, month_disagrees, display_type, profile_count_raw,
            CASE WHEN display_type IN ('scaled','integer') THEN display_value END like_display,
            substr(retrieved_at,1,10) collected
            FROM analysis WHERE analysis_month BETWEEN ? AND ? ORDER BY account,analysis_month,video_id""",
                              con,params=DATES)
        counts = pd.read_sql_query("""SELECT sample_status, count(*) rows_n,count(distinct video_id) ids
            FROM media WHERE analysis_month BETWEEN ? AND ? GROUP BY sample_status""",con,params=DATES)
    months=pd.period_range(*DATES,freq="M").astype(str)
    n=d.groupby(["account","month"]).size().unstack()
    if n.shape!=(7,95) or n.isna().any().any() or list(n.columns)!=list(months):
        raise ValueError("Account calendar changed")
    if not d.video_id.is_unique or not d.video_id.str.fullmatch(r"\d{19}").all() or len(d)!=186284:
        raise ValueError("Source changed")
    d["title_clean"]=d.pop("title").str.replace("\x00","",regex=False)
    if d.title_clean.str.contains(r"[\r\n\t]").any() or (d.title_clean.str.len()==0).any():
        raise ValueError("Check invalid text")
    d["title_length"]=d.title_clean.str.len()
    d["text"]=d.title_clean.map(lambda t: clean_text(t) or t)
    d["group"]=d.text.map(normalize)
    d["like_display"]=d.like_display.astype("Int64")
    if d.like_display.dropna().lt(0).any():
        raise ValueError("Negative value")
    return d,counts


def draw(d, prior):
    rng=np.random.default_rng(SEED)
    seen=set(d.loc[prior,"group"])
    chosen=[]
    def take(df,n,role):
        for j in rng.permutation(df.index):
            key=d.at[j,"group"]
            if key not in seen:
                chosen.append((int(j), role))
                seen.add(key)
                n-=1
                if n==0:
                    break
    future=d[d.month>="2026-01"]
    for _,block in future.groupby(["account","month"]):
        take(block,8,"test2026")
    past=d[d.month<"2026-01"]
    for _,block in past.groupby(["account","month"]):
        take(block,1,"train")
    hint=past.title_clean.str.contains(
        r"？|\?|下一秒|接下来|后续|结局|没想到|这一幕|这一招|这样说|如何|到底|发生了什么|揭秘|回应|真相|背后|答案|这样做|这样答|反转|一个动作|一个举动|一席话|怎么|原因|这几|看完|这些|为何|说了啥")
    take(past[hint],500,"extra")
    rng.shuffle(chosen)
    idx=pd.DataFrame(chosen,columns=["row","role"])
    idx["id"]=np.arange(len(idx))+1
    idx["video_id"]=d.loc[idx.row,"video_id"].to_numpy()
    assert not d.loc[idx.row,"group"].duplicated().any()
    assert not set(d.loc[idx.row,"group"]) & set(d.loc[prior,"group"])
    return idx


def prepare():
    OUT.mkdir(exist_ok=True)
    LABELS.mkdir(exist_ok=True,parents=True)
    d,c=frame()
    prior=sample(d)
    idx=draw(d,prior["index"])
    data="".join(f"{i}\t{d.at[k,'title_clean']}\n" for i,k in zip(idx.id,idx.row))
    fname=LABELS/"blind.tsv"
    if fname.exists() and (data!=fname.read_text() or
       not idx.equals(pd.read_csv(LABELS/"index.csv",dtype={"video_id":str}))):
        raise ValueError("Blind rows differ")
    if not fname.exists():
        fname.write_text(data)
        idx.to_csv(LABELS/"index.csv",index=False,encoding="utf-8-sig")
    (OUT/"blind.tsv").write_bytes(fname.read_bytes())
    save(idx,"index.csv")
    print("Blind",len(idx),idx.role.value_counts().to_dict(),digest(fname),flush=True)
    save(c,"筛选.csv")
    cov=d.groupby(["account","month"]).agg(n=("video_id","size"),likes=("like_display","count"),
               median=("like_display","median"),boundary=("proxy_boundary","sum")).reset_index()
    save(cov,"月份覆盖.csv")
    print("Frame",len(d),d.like_display.count(),len(cov),d.group.nunique(),flush=True)
    old=read_data()
    old_idx=pd.Index(old.video_id).get_indexer(d.video_id)
    overlap=old_idx>=0
    if not np.array_equal(old.text.to_numpy()[old_idx[overlap]],d.text.to_numpy()[overlap]):
        raise ValueError("Old text changed")
    v=np.empty((len(d),512),dtype="float32")
    v[overlap]=get_vectors(old)[old_idx[overlap]]
    if (d.month.lt("2026-01").to_numpy()!=overlap).any():
        raise ValueError("Previous window changed")
    codes,docs=pd.factorize(d.loc[~overlap,"text"])
    v[~overlap]=encode(docs.tolist())[codes]
    key=digest(DB)
    np.savez(OUT/"vectors.npz",v=v,ids=d.video_id.to_numpy(dtype="U19"),source=key)
    flags=detect(d.title_clean.map(clean_text))
    save(pd.concat([d[["video_id"]],flags.drop(columns="evidence")],axis=1),"九类.csv")
    topic(d,v)
    files=["blind.tsv","index.csv","vectors.npz","九类.csv","议题.csv"]
    (OUT/"panel.json").write_text(json.dumps({"db":key,**{f:digest(OUT/f) for f in files}},
                    ensure_ascii=False,indent=2))
    print("Panel ready",flush=True)


def topic(d,v):
    from threadpoolctl import threadpool_limits
    from bertopic import BERTopic
    from bertopic.dimensionality import BaseDimensionalityReduction
    from sklearn.cluster import MiniBatchKMeans
    from sklearn.feature_extraction.text import CountVectorizer
    from topics import _tokens
    model=BERTopic(language="chinese",umap_model=BaseDimensionalityReduction(),
        hdbscan_model=MiniBatchKMeans(n_clusters=25,n_init=10,batch_size=2048,random_state=42),
        vectorizer_model=CountVectorizer(tokenizer=_tokens,token_pattern=None,max_features=20000))
    with threadpool_limits(limits=2):
        labels,_=model.fit_transform(d.text.tolist(),embeddings=v)
    counts=np.bincount(labels)
    if len(counts)!=25 or not counts.min():
        raise ValueError("Topic partition")
    save(pd.DataFrame({"video_id":d.video_id,"topic":[f"T{i+1:02}" for i in labels]}),"议题.csv")
    save(pd.DataFrame([(f"T{i+1:02}",n," ".join(w for w,_ in model.get_topic(i) if w))
                       for i,n in enumerate(counts)],columns=["topic","n","keywords"]),"议题词.csv")


if __name__=="__main__":
    prepare()
