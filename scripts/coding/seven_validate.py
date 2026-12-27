"""Frozen five-fold validation. Do not tune on pooled out-of-fold results."""
import re
import json

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support, mean_absolute_error
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.svm import SVR
from threadpoolctl import threadpool_limits

from seven import OUT, SEED, digest, save
from seven_models import get_vectors

# All predictors use the visible text. No popularity, dates, account or topics.
EMO = [
    r"[!！❗]",r"[!！❗]{2,}|(?:[!！❗].+){2}",r"[\U0001F300-\U0001FAFF❤🙏]|爱心|赞啊|比心|鼓掌",
    r"加油|致敬|谢谢|感谢|点赞|英雄|骄傲|自豪|敬意|伟大|榜样|了不起|最美|辛苦|好样|真棒|好帅|大赞",
    r"泪|感动|心疼|破防|感人|不舍|动容|看哭|哽咽|心酸|哭了|送别|一路走好|哀悼|悲痛|难过|缅怀|痛心",
    r"愤怒|怒斥|愤慨|气愤|恶劣|恶心|气人|谴责|反对|荒谬|无耻|抹黑|污蔑|绝不|坚决|可恨|严惩",
    r"暖|爱你|爱了|浪漫|可爱|笑|幸福|温柔|惊喜|安心|温馨|美好|快乐|善良|感恩|甜蜜|美丽|治愈",
    r"震撼|太燃|热血|威武|霸气|好酷|霸气|厉害|精彩|惊艳|超强|硬核|奇迹|壮观|高燃|好美|惊心|揪心|好险|担心",
    r"祝|希望|愿|期待|平安|恭喜|欢迎|盼|好运|请|注意|提醒|早安|记住|纪念|铭记|别忘",
    r"太.{1,5}了|真是|多么|实在|超级|非常|真的|强烈|令人|让人|满满|好[美帅棒]|感叹|终于|忍不住",
    r"啊|呀|吧|哦|哇|啦|呢|呀|哈|！|~|～|网友|我们|你|我[的们爱]",
    r"通报|据.{0,9}消息|表示|发布|宣布|新闻发布会|记者|近日|出席|会见|新华社|当地时间|确诊|调查|新增",
]
GAP = [
    r"[?？]", r"[?？]\s*(?:#\S+\s*)*$", r"怎么|如何|为何|为什么|什么|哪[里儿个些项]|是否|能否|谁|多少|几[个种]|怎样|啥|吗|咋|多[久远难]",
    r"有何|如何|为何|为什么|怎么|到底|究竟|原因|怎么回事|背后|真相|答案|结果|揭秘|真相|秘密|原来|竟然|没想到",
    r"回应|答复|回答|发声|有话说|说了啥|表态|最新进展|这样说|这么说|这么做|这样做|这样答|这句话|他的回答",
    r"[?？].{0,24}(?:回应|发声|答|这样说|来了|告诉你)", r"下一秒|随后|结局|后续|接下来|接着|没想到|反转|结果却|结尾|最后|接下去",
    r"这[些个样里一位几件招]|如此|这么|下列|这一幕|一个[动作]|那一刻", r"看视频|戳|点击|看完|快看|一起听|来听|听听|带你|告诉你|带您|看这里|看完|看懂|速看|快来|一起来看|了解一下",
    r"你怎么看|你觉得|你会|你最|你想|你还记得|你知道吗|你愿意|你喜欢|你想对|你呢|你们|留言|评论区|投票|猜猜|想不想",
    r"[?？].{0,18}[:：]|[:：].{6,}",r"[?？][^#]{12,}",r"[?？][^#]{30,}",r"[:：]",r"？.*？",
    r"提醒|注意|紧急通知|刚刚|重磅|官宣|警惕|权威解读|重要通知",r"看完|瞬间|极度舒适|说出|一席话|亮了|火了|刷屏|引热议|令人|让人",
]


def read_pass(path, sha, n):
    head, *rows = path.read_text().strip().splitlines()
    if head.strip()!=sha or len(rows)!=(n+9)//10:
        raise ValueError(f"Sample mismatch {path}")
    items = []
    for i, line in enumerate(rows):
        start, *codes = line.split()
        if int(start)!=10*i+1 or len(codes)!=min(10,n-10*i):
            raise ValueError(f"Check order at {start} in {path}")
        for j, code in enumerate(codes):
            if not re.fullmatch(r"(?:0O|[123][PNM])[01U]",code):
                raise ValueError(f"{path} item {int(start)+j} {code}")
        items.extend(codes)
    return pd.Series(items)


def sample(d):
    m = pd.read_csv(OUT/"盲样索引.csv",dtype={"video_id":str})
    m = m.merge(d.reset_index()[["index","video_id","title_clean","text","account","month"]],
                how="left",on="video_id",validate="1:1")
    blind = OUT / "blind.tsv"
    if blind.read_text()!="".join(f"{i}\t{t}\n" for i,t in zip(m.id,m.title_clean)):
        raise ValueError("Text/ID mismatch")
    for key in "AB":
        labels = read_pass(OUT/f"{key}.txt",digest(blind),len(m))
        m["e"+key] = labels.str[0].astype(int)
        m["v"+key] = labels.str[1]
        m["g"+key] = labels.str[2]
    m["emotion"] = (m.eA + m.eB)/6
    m["valence"] = m.vA.where(m.vA==m.vB, "U")
    m["gap"] = pd.to_numeric(m.gA.where(m.gA.eq(m.gB)), errors="coerce")
    m["joint"] = m.gap*m.emotion.gt(0)
    m["interaction"] = m.gap*m.emotion
    return m


def rate_agreement(s):
    rows = []
    for key, classes, weight in [("e",[0,1,2,3],"linear"),("v",["P","N","M","O"],None),("g",["0","1"],None)]:
        a,b = s[key+"A"],s[key+"B"]
        ok = a.isin(classes)&b.isin(classes)
        rows.append((key,ok.sum(),sum((a==b)&ok),cohen_kappa_score(a[ok],b[ok],labels=classes,weights=weight)))
    save(pd.DataFrame(rows,columns=["measure","comparable","agree","kappa"]), "双判一致性.csv")


def metrics(y, pred, key):
    if key=="emotion":
        a = np.rint(y*6).astype(int)
        b = np.floor(np.clip(pred,0,1)*6+.5).astype(int)
        k = cohen_kappa_score(a,b,labels=list(range(7)),weights="linear")
        mae = mean_absolute_error(y,pred)
        return dict(kappa=k, mae=mae, passed=bool(k>=.60 and mae<=.17))
    p,r,f,_ = precision_recall_fscore_support(y,pred,average="binary",zero_division=0)
    return dict(positive=int(sum(y)),predicted=int(sum(pred)),precision=p,recall=r,
                f1=f,passed=bool(p>=.60 and r>=.60 and f>=.70))


def cues(d,key):
    pats = [re.compile(p) for p in (EMO if key=="emotion" else GAP)]
    return np.asarray([[int(bool(p.search(t))) for p in pats]+[np.log1p(len(t))/3] for t in d],dtype=np.float32)


def estimator(key):
    if key=="emotion":
        return SVR(kernel="rbf", C=1.2,epsilon=.055,gamma=.45)
    return LogisticRegression(C=3, class_weight="balanced",max_iter=1000,random_state=SEED)


def fit_model(text, vecs, base, ids, y, key):
    bow = TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True)
    bow.fit(text[ids])
    def transform(idx):
        return hstack([csr_matrix(vecs[idx]*1.7),bow.transform(text[idx])*.72,
                       csr_matrix(base[idx]*(.38 if key=="emotion" else .72))],format="csr")
    model = estimator(key).fit(transform(ids),y)
    def predict(idx):
        return np.clip(model.predict(transform(idx)),0,1)
    return predict


def validate(d):
    s = sample(d)
    rate_agreement(s)
    groups = s.text.str.normalize("NFKC").str.replace(r"\s+","",regex=True)
    split = StratifiedGroupKFold(n_splits=5,shuffle=True,random_state=SEED)
    s["fold"] = 0
    for i, (_, test) in enumerate(split.split(s,s.gap.fillna(-1).astype(int),groups),1):
        s.loc[test,"fold"]=i
    assert s.fold.min()>0 and s.groupby(groups).fold.nunique().max()==1
    print("Blinded",s.gap.value_counts(dropna=False),flush=True)
    v = get_vectors(d)
    text = d.title_clean.to_numpy()
    log = []
    expanded = d[["video_id"]].copy()
    with threadpool_limits(limits=2):
        for key in ["emotion","gap"]:
            known = s[key].notna()
            base = cues(text,key)
            col = key+"_oof"
            for i in range(1,6):
                train = known & (s.fold!=i)
                test = known & (s.fold==i)
                predict = fit_model(text,v,base,s.loc[train,"index"].to_numpy(),s.loc[train,key],key)
                s.loc[test,col] = predict(s.loc[test,"index"].to_numpy())
                log.append(dict(measure=key,fold=i,n=sum(test),**metrics(s.loc[test,key],s.loc[test,col],key)))
            score = metrics(s.loc[known,key],s.loc[known,col],key)
            log.append(dict(measure=key,fold="pooled",n=sum(known),**score))
            print(key,score,flush=True)
            if score["passed"]:
                predict = fit_model(text,v,base,s.loc[known,"index"].to_numpy(),s.loc[known,key],key)
                expanded[key] = np.concatenate([predict(np.arange(i,min(i+2048,len(d)))) for i in range(0,len(d),2048)])
                expanded.loc[s.loc[known,"index"],key]=s.loc[known,col].to_numpy()
    save(pd.DataFrame(log),"五折验证.csv")
    safe = pd.read_csv(OUT/"文案与九类特征.csv",usecols=["video_id","title_clean","escaped"],
                       dtype={"video_id":str},keep_default_na=False)
    s = s.drop(columns=["text","index","title_clean"]).merge(safe,on="video_id",validate="1:1")
    save(s,"双轮语义编码.csv")
    save(expanded,"通过验证的变量.csv")
    sources = [OUT/n for n in ("blind.tsv","A.txt","B.txt","议题组.csv","通过验证的变量.csv","双轮语义编码.csv")]
    sources += [OUT.parent.parent/n for n in ("seven_models.py","seven_validate.py")]
    (OUT/"验证校验.json").write_text(json.dumps({p.name:digest(p) for p in sources},ensure_ascii=False,indent=2))
