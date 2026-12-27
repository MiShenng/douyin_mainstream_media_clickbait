"""Separate development iteration, keeping the 840-row evaluation untouched."""
import argparse
import json
import re

import numpy as np
import pandas as pd

import gap_implicit as i
from gap_implicit import b,g

OUT=i.OUT/"答案复核"
SEED=67283


def save(s,name):
    s.to_csv(OUT/(name+".csv"),index=False,encoding="utf-8-sig",float_format="%.10g")


def main_clause(t):
    # Avoid letting unrelated topic tags look like the answer to a question.
    t=b.TRAILER.sub("",t)
    t=re.split(r"网友(?:表示|直呼|留言|说|感慨|评价|评论|点赞)?[：:]",t)[0] or t
    t=re.sub(r"(?:\s*#[^#\s，。！？?：:]{1,7})+\s*$","",t)
    return i.words(t) or i.words(b.body(t))


FOCUS=re.compile(r"这(?:样|么|种|些|类|几|番|句|[一二三四五六七八九十两0-9]+[种个项条句份组])|几个|几[样条个种]|一(?:句|番|个|份|件|段|幕)|[一二三四五六七八九十两几0-9]+[大项条种个句点招]|一个字|这件事|当时的|特别|特殊|从未|神秘|一招|另[有类]|又有|最后|秘密|新规|该不该|隐藏|哪里|什么|如何|怎么|为什么|是否|为何|几个|哪[些种个位]|时间|日期|原因|真相|答[复案]|办法|提[问醒]|细节|方式|变化|结果|背后|能否|何以|有多|反应|动作|做法|行为|对话|表情|举动|回复|回应|评价|揭秘|提示|转存|注意|记住|教你|千万|亮了|惊喜|礼物|愿望|问题|原来|定了|曝光|[?？]")
WHAT=re.compile(r"怎么|什么|为啥|怎[样么]|谁|如[何]|何以|为何|为[什么]|何时|是否|能否|多少|会不会|可否|是[谁啥]|哪|哪里|几[个种时]|有多|多久|咋|是否|真的[吗么]|有没有|怎么[样办]|如何|要不要|意味着|何在|安全[吗么]|能不能|怎么样|哪里|该不该|有何|如何|缘何|需不需要|可以.{1,8}吗")
TEASE=re.compile(r"(?:揭[晓秘]|答案在|讲给你|这里有|在这里|一起[去来]|告诉|一起来|解答|来[看听]|听听|来看|视频.{0,5}(?:揭晓|解答|有答案)|这样(?:做|说|建议|回应|答|回答|认为)|这么[做说]|为你|教你|[问？]答|给你|揭秘|给出|答案|解读|带你|教您|[一看]起看|戳|[👇→↓])")
ASKUSER=re.compile(r"想不想|还记得|你呢|你怎么看|你见过吗|猜猜看|你[们愿想会敢].{0,6}(?:点赞|喜欢|认为|心动|看过|觉得|学会|分享|选|支持|期待)|你.{0,5}(?:喜欢|想来|知道吗|想起|想说|想去|还想|准备好|看好|觉得|赞同|愿意|想拥有|能认出|还记得|怎么选|认得|感受|期待|想拥有|心动|了解吗)|你[也还].{0,5}吗|你.{0,6}了吗|你有.{0,4}吗|你想|我[们的].{0,5}吗|你来|你会|谁还|怎么看|投票|评论区|赶快留言|你家|想对|有没有你|你认为|说说你|喜欢吗")
RHET=re.compile(r"怎么能|何[尝必]|哪有|哪里[是有]|谁[能会还不]|谁给|凭什么|哪来的|岂|有何资格|要不要脸|不就是|何来|究竟是何居心|难道|谁说|怎么就|怎能|反问|质问|怒斥|是不是很|有什么资格|多么|该有多|有多[帅美萌]|算什么|还敢|能不|哪里会|是不是[很太]|要不|服不服|有木有|霸气[回反]击")
DYNAMIC=re.compile(r"发现|掏出|突然|见到|路过|随后|赶来|发现|接过|主动|帮[助忙]|[递交]给|赠送|送上|成功|终于|立刻|送给|决定|及时|迅速|一把|连忙|[抱扶举背]起|赶往|敬礼|鞠躬|获救|用[手脚]|拿出|开门|进行|展示|发声|提[供醒]|发布|给予|宣[止布]|当场|避免|并将|不慎|遭遇|冲进|惊险|事发|凌晨|冲上|赶紧|实施|拍下|全程|连续|捐献|碰到|遇到|救出|飞身|施救|抢救|冲了|致谢|大哭|落泪|没想到.{2,9}(?:却|是|就)")
VALUE=re.compile(r"[一二三四五六七八九十两0-9]+[个项组种句条点大类]?(?:必[须看]|重点|任务|话|措施|回复|信号|约定|人群|问题|秘密|理由|建议|原因|诀窍|招|方法|妙招|指标|句|细节|技巧|动作|提醒|步骤|字|要点|办法|特征|方面|习惯|新规|意见|情况|回应|秘诀|规定|行为|条件|陷阱|疑问|错误|知识|操作|变化|地方)|这(?:几|些|类|种|个|一|份|几种|几类).{0,5}(?:人|新规|药|食|情况|做法|建议|政策|话|动作|条件|技巧|方法|问题|风险|变化|地区|福利|物品|内容|步骤|细节|车|机会|视频|行为|信息|提醒|时间|举措|字|操作|事|标准|数字)|一[招步]|小妙招|[一二三四五六七八九十几两0-9]+个“|教[你您]|有了[新好]消息")
WISH=re.compile(r"特别|神秘|意外|一个|小小|一[个份件句段]|惊喜|暖心|心愿|约定|礼物|细节|想法|一番|等到|第一次|最后|接下来|下一秒|然后|结果|这个|这种|这些|原来|这番|一句|这样|如此|这么|才知道|他们|简单|小事")
NOUN=re.compile(r"礼物|秘密|惊喜|心愿|愿望|问题|约定|新变化|一[段番]话|好消息|嘱咐|信息|反应|举动|回答|答复|处理|应对|对话|话|态度|动作|决定|操作|表现|表情|做法|回复|行为|选择|方式|[评问]价|祝福|请求|提醒|考验|建议|结果|秘籍|真相|例子|意见|名字|答案|细节|办法|计划|信号|事项|措施")
REACTION=re.compile(r"惊|绝|真|让人|看[到哭]|令人|瞬间|暖|惊呆|赞|动容|心疼|感|触动|感人|泪|可爱|逗|笑|激动|哭|亮了|破防|精彩|一绝|全场|充满|出乎|意外|有趣|神|难忘|亲切|给力|不简单|戳|感动|太|别样|泪目|霸气|着实|肃然|超")
NUMANS=re.compile(r"(?:(?:\d{1,4}月)?\d+[日号时分秒岁]|[上下今明昨]午|[今昨明]天|[一二三四五六七八九十0-9]+时|\d+[%％]|[一二三四五六七八九十0-9]+[天米斤人万亿])")


def context(t):
    s=main_clause(t)
    k=max(s.rfind("?"),s.rfind("？"))
    q=k>=0
    end=re.split(r"(?:[（(][^）)]*[）)])",s[k+1:])[0] if q else ""
    direct=bool(re.search("答[：:]|[：:]|已经|因为|原来|其实|不是|不行|就是|是的|没问题|应当|为何|原因|只要|并不|分别|比如|包括|这样做|正在|说明|竟然|告诉大家|当场|目前|不会|不要|要[谨小]|没想到|最[早晚]|是|拿出|会上|发现|提出|开始|成功|有望|提高|不必|专家[称说]|分享|显示|[一二三]是",end))
    defer=bool(TEASE.search(end))
    person=bool(ASKUSER.search(s))
    rhet=bool(RHET.search(s))
    tell=bool(re.search("这样[回说做答]|这么[做说]|听他|问问|教你|小妙招|听听|来了解|支招|听[谁他]|这么说|邀请|要了解|答案|告诉你|这就|去看|解读|揭[秘晓]|一起来[听看]",end))
    closed=bool(re.search(r"(?:^|[， 。]|.{1,6})(?:中方|[美国]方|外交部|使馆|官方|国务院|警方|政府|[发当]事人|国台办|部门|海警局|国防部|商务部|中方|战区|律师|媒体|当局|本人).{0,7}(?:回应|表态|发布|发声|通报|表示|发言|明确|答复)[。！!]*$|(?:原因|情况|结果|详情).{0,9}(?:未知|待查|调查|核查|尚未|不明)",s))
    quoted=bool(re.search(r"[‘“][^’”]*[?？][^”’]*[”’]",s))
    qa=q and bool(WHAT.search(s[:k]))
    definite=bool(re.match(r"^(?:答案是(?![？?…])|(?:今|明|昨)天[。！!]*$|(?:今天|明天|上午|下午|今晚|中午)?\d+[时月日分点]|[上下]午[一二两三四五六七八九十]+点|原来是|因为|对[！。]|没问题|是的|有[！。]|没有[！。])",end))
    delivered=q and (definite or (not defer and (direct or len(end)>6)))
    openq=q and not (delivered or person or rhet or quoted) and (not end or tell or defer or len(end)<=3)
    give=bool(i.COMPLETE.search(s))
    speech=bool(re.search(r"[“‘][^”’]{4,}[”’]",s))
    hand=bool(re.search("原来[是，]|所以|因为|分别|包括|首先|[一二三]是|①|、.{1,12}、|具体为|[：:]“|也就是说|结果是|就是|原因是|只[要是]|有了答案|已经|是个|其实是|即[，：:]|名叫|提醒[：:]",s))
    action=len(DYNAMIC.findall(s))
    extra=[q,qa,openq,delivered,direct,defer,person,rhet,closed,quoted,tell,
        q and not end,q and not (rhet or person),q and qa and not end,
        openq and qa,qa and delivered,qa and not delivered,q and person and not qa,
        bool(q and end and not tell),q and quoted and not tell,
        len(end)/20,len(s)/45,s.count("。"),s.count("，")/4,hand,speech,give,action/3,
        bool(re.search(r"(?:到底|究竟|为何|怎么|为什么|如何|什么|哪[里个些]|谁|有多|能否|是否|有何|意味着|哪个|多长时间|多久|哪里|何时|何处|缘何).{0,20}[？?。!！]*$",s)),
        bool(re.search(r"[？?].{1,50}[？?]",s)),bool(re.search(r"(?:戴上|这个人|老师|他说|妈妈|爷爷|爸爸|老师|大爷|男子|海军|师傅|妹妹|小伙|哥哥|丈夫|孩子|女子|儿子|姐姐|交警|火车|消防|民警|弟弟|女孩|小孩|女儿|家长)",s)),
        bool(re.search(r"发言人|会议|习近平|政协|人大|出席|外交部|讲话|重要|新华社|会见|现场视频|军事|同志|中国[军代]|国家主席",s))]
    for rg in [*i.RULES[:9],VALUE,NOUN,WISH,REACTION,FOCUS]:
        m=rg.search(s)
        a,z=(s[:m.start()],s[m.end():]) if m else ("","")
        yes=bool(m)
        extra.extend([yes,yes and len(z)<12,yes and len(z)<4,yes and len(a)<9,
            bool(i.COMPLETE.search(z)),bool(i.COMPLETE.search(a)),bool(DYNAMIC.search(a)),
            bool(DYNAMIC.search(z)),bool(NUMANS.search(z)),bool(REACTION.search(z)),
            bool(EMPHASIS.search(a)),yes and not (give or speech or hand),
            yes and not hand and action<2,yes and (hand or action>1),yes and bool(speech),
            yes and len(s)<45,yes and bool(WISH.search(a)),yes and bool(NOUN.search(z)),
            yes and bool(TEASE.search(s)),yes and action==0,
            yes and bool(re.search(r"…。?|\.{2,}|[→↓]",z))])
    return np.asarray(extra,dtype="float32")


EMPHASIS=re.compile(r"只有|一[个份]|最后|下一秒|原来|这[个番些类]|的|这样|特殊|神秘|重要|必看|千万|提醒|特别|照顾|注意|分享|一个|最后|收藏|接下来|一句|一段|一番|警惕|千万|当心|提出|这|首次|简单|方法|了解|表示|几个")


def design(ts):
    return np.array([np.r_[context(t),i.evidence(t),b.features(t)] for t in ts],dtype="float32")


def fit_model(x,t,fit):
    y=t.y.values[fit].astype(int)
    w=np.where(
        t.source.iloc[fit].isin(["second","supplement"]),1.65,1.)
    tree=b.HistGradientBoostingClassifier(max_iter=150,learning_rate=.065,l2_regularization=1.8,
        max_leaf_nodes=9,min_samples_leaf=9,random_state=SEED,early_stopping=False)
    lin=b.LogisticRegression(C=.22,max_iter=650)
    with b.threadpool_limits(limits=2):
        return [m.fit(x,y,sample_weight=w) for m in [tree,lin]]


def score(models,x):
    return .48*models[0].decision_function(x)+.52*models[1].decision_function(x)


def data():
    if g.digest(i.OUT/"冻结.json")!="c12662bbc2d4951cf9fcf669899bd94734e6af966dbb170389901a1db4673573":
        raise ValueError("Original freeze mismatch")
    i.check(json.loads((i.OUT/"冻结.json").read_text())["hashes"])
    i.check(json.loads((i.OUT/"复训.json").read_text()))
    d,t,raw,fit,out,s=i.final_data()
    with np.load(i.OUT/"定向复训.npz") as model:
        if not np.array_equal(model["fit"],t.row.values[fit]):
            raise ValueError("New training rows")
    dev=s.source.ne("test").to_numpy()
    return d,t,raw,fit,out[dev],s[dev].copy().reset_index(drop=True)


def compare():
    OUT.mkdir(exist_ok=True)
    if (OUT/"锁定.json").exists():
        raise ValueError("Locked")
    d,t,raw,fit,dev,s=data()
    models=fit_model(design(raw[fit]),t,fit)
    base=pd.read_csv(i.OUT/"开发预测.csv",dtype={"video_id":str})
    if not np.array_equal(base.video_id,s.video_id) or not np.array_equal(base.y,s.y):
        raise ValueError("Development order changed")
    pred=b.expit(score(models,design(raw[dev])))
    mix=.55*pred+.45*base["语义加句式_score"].values
    res,choices=i.compare_dev(s,{"答案结构":pred,"联合判断":mix})
    old=pd.read_csv(i.OUT/"开发比较.csv")
    old=old[old.method=="语义加句式"]
    joint=pd.concat([old,res],ignore_index=True)
    print(joint.to_string(index=False))
    save(joint,"开发对照")
    return joint,d,t,raw,fit,dev,s,models,base


def select_frame(d,seen):
    exclude=set(d.loc[seen,"keys"])|{""}
    loose=set(d.loc[seen,"caption"].map(i.loose_key))|{""}
    pool=d.loc[~d["keys"].isin(exclude),["account","month","caption"]].copy()
    pool["keys"]=pool.caption.map(i.loose_key)
    rows=i.reserve(pool,loose,np.random.default_rng(SEED),i.PER_YEAR)
    if len(rows)!=i.N or set(d.loc[rows,"keys"])&exclude or d.loc[rows,"keys"].duplicated().any():
        raise ValueError("Prior exposure to text")
    return rows


def bge(text):
    import torch
    from torch import nn
    from transformers import AutoModel,AutoTokenizer
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(b.r.CHECKPOINT,local_files_only=True)
    bert=AutoModel.from_pretrained(b.r.CHECKPOINT,local_files_only=True,use_safetensors=True,
                                    attn_implementation="eager")
    net=nn.ModuleDict({"bert":bert,"head":nn.Sequential(nn.Dropout(.15),
        nn.Linear(bert.config.hidden_size*2,112),nn.GELU(),nn.Dropout(.10),nn.Linear(112,1))})
    model=torch.load(i.OUT/"定向复训.pt",map_location="cpu",weights_only=True)
    missing,unexpected=net.load_state_dict(model,strict=False)
    if unexpected or any(not k.startswith(("bert.embeddings.","bert.encoder.layer.0.","bert.pooler.")) for k in missing):
        raise ValueError("Invalid BGE weights")
    net.to("mps" if torch.backends.mps.is_available() else "cpu").eval()
    device=next(net.parameters()).device
    scores=[]
    with torch.no_grad():
        for start in range(0,len(text),48):
            x=tok(text[start:start+48],padding=True,pad_to_multiple_of=8,truncation=True,
                  max_length=160,return_tensors="pt").to(device)
            h=net.bert(**x).last_hidden_state
            mask=x.attention_mask.unsqueeze(-1)
            avg=(h*mask).sum(1)/mask.sum(1)
            scores.extend(net.head(torch.cat((h[:,0],avg),1)).flatten().cpu().tolist())
    return np.array(scores)


def lock():
    joint,d,t,raw,fit,dev,s,models,base=compare()
    for part in ("全部","无问号"):
        perf=joint[joint.part==part].set_index("method")
        if perf.at["联合判断","f1"]<=perf.at["语义加句式","f1"]:
            raise ValueError("Development gain not confirmed")
    cut=joint.loc[(joint.part=="全部")&(joint.method=="联合判断"),"threshold"].item()
    _,used=i.previous()
    seen=np.union1d(used.row,t.row)
    rows=select_frame(d,seen)
    fresh=d.loc[rows,["video_id","account","month","retry_any"]].rename_axis("row").reset_index()
    fresh.insert(0,"id",np.arange(1,i.N+1))
    fresh=fresh.rename(columns={"retry_any":"旧二版"})
    alltext=np.r_[raw,d.loc[rows,"caption"].to_numpy()]
    target=np.r_[dev,len(raw)+np.arange(i.N)]
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(b.r.CHECKPOINT,local_files_only=True)
    ids=tok([i.words(x) for x in d.loc[np.r_[seen,rows],"caption"]],truncation=True,max_length=160)["input_ids"]
    prev={tuple(x) for x in ids[:-i.N]}
    latter={tuple(x) for x in ids[-i.N:]}
    if prev&latter or len(latter)!=i.N:
        raise ValueError("Duplicate neural inputs")
    sem=bge([i.words(x) for x in alltext[target]])
    form=i.structural(alltext,fit,target,t)
    combination=b.expit(.38*sem+.62*form)
    check_scores(combination)
    maxdiff=np.abs(combination[:len(s)]-base["语义加句式_score"].values).max()
    print("Restored score max diff",maxdiff)
    if maxdiff>1e-3 or not np.array_equal(combination[:len(s)]>=.22,base["语义加句式"]):
        raise ValueError("Cannot restore source model")
    new=b.expit(score(models,design(alltext[target[len(s):]])))
    check_scores(new)
    fresh["语义加句式"]=(combination[len(s):]>=.22).astype(int)
    fresh["联合分数"]=.55*new+.45*combination[len(s):]
    fresh["联合判断"]=(fresh["联合分数"]>=cut).astype(int)
    save(fresh,"冻结预测")
    (OUT/"再检.tsv").write_text("".join(f"{j}\t{txt}\n" for j,txt in zip(fresh.id,d.loc[rows,"caption"])))
    files={k:g.digest(OUT/k) for k in ["再检.tsv","冻结预测.csv","开发对照.csv"]}
    (OUT/"锁定.json").write_text(json.dumps({"method":"联合判断","cut":cut,"files":files},ensure_ascii=False))
    print("New audit",len(fresh),"threshold",cut,g.digest(OUT/"锁定.json"))


def check_scores(values):
    if not np.isfinite(values).all() or np.any(values<0) or np.any(values>1):
        raise ValueError("Invalid score")


def combine(s1,s2):
    if len(s1)!=i.N or len(s2)!=i.N or set(s1.video_id)&set(s2.video_id):
        raise ValueError("Audits must be disjoint")
    cols=["video_id","account","month","mark","grade","y","旧二版","语义加句式"]
    joint=pd.concat([s1[cols].assign(batch=1),s2[cols].assign(batch=2)],ignore_index=True)
    if (not joint.video_id.is_unique or not np.array_equal(joint.y,joint.grade.gt(0))
            or not joint[cols[-2:]].isin([0,1]).all().all()):
        raise ValueError("Invalid paired data")
    scores=[]
    for tag,v in [("全部",joint),("无问号",joint[~joint.mark]),("有问号",joint[joint.mark])]:
        for name in cols[-2:]:
            scores.append(dict(part=tag,method=name,**i.metric(v,v[name])))
    return pd.DataFrame(scores),i.paired(joint,"语义加句式",split_batch=True)


def audit():
    if g.digest(OUT/"锁定.json")!="3fceb68b69ca8fd798841d9cf23b5732da165fccfa3bdc1447c6a186717a9fe5":
        raise ValueError("New audit specification changed")
    lock=json.loads((OUT/"锁定.json").read_text())
    for f,h in lock["files"].items():
        if g.digest(OUT/f)!=h:
            raise ValueError(f"Changed after freezing: {f}")
    m=lock["method"]
    methods=["旧二版","语义加句式",m]
    s=pd.read_csv(OUT/"冻结预测.csv",dtype={"video_id":str})
    raw=pd.read_csv(OUT/"再检.tsv",sep="\t",quoting=3,names=["id","caption"],keep_default_na=False)
    check_scores(s["联合分数"].values)
    first=pd.read_csv(i.OUT/"留出索引.csv",dtype={"video_id":str})
    if (len(s)!=i.N or not np.array_equal(s.id,np.arange(1,i.N+1)) or not s.id.equals(raw.id)
            or not s.video_id.is_unique or (set(first.video_id)&set(s.video_id))
            or not s[methods].isin([0,1]).all().all()
            or not np.array_equal(s[m],s["联合分数"].ge(lock["cut"]))):
        raise ValueError("Validation mismatch")
    s["grade"]=i.labels(OUT/"再检判读.txt",len(s))
    s["y"]=s.grade.gt(0).astype(int)
    s["mark"]=raw.caption.str.contains(i.MARK)
    s["caption"]=raw.caption.str.replace(r"^(\s*[=+@-])",r"'\1",regex=True)
    s["error"]=np.select([s.y.gt(s[m]),s.y.lt(s[m])],["漏报","误报"],default="一致")
    results=[]
    grades=[]
    for tag,part in [("全部",s),("无问号",s[~s.mark]),("有问号",s[s.mark])]:
        for method in methods:
            results.append(dict(part=tag,method=method,**i.metric(part,part[method])))
        for k,v in part.groupby("grade"):
            grades.append(dict(part=tag,grade=k,n=len(v),**{a:v[a].sum() for a in methods}))
    ci=i.paired(s,m)
    against=i.paired(s.drop(columns="旧二版").rename(columns={"语义加句式":"旧二版"}),m)
    diff=against[against.method=="F1差值"].assign(method="联合判断减语义加句式")
    ci.loc[ci.method=="F1差值","method"]="联合判断减旧二版"
    ci=pd.concat([ci,diff],ignore_index=True)
    save(s,"逐条对照")
    save(s[s.error!="一致"],"盲判分歧")
    save(pd.DataFrame(results),"盲样验证")
    save(pd.DataFrame(grades),"分级检出")
    save(ci,"配对区间")
    print(pd.DataFrame(results).to_string(index=False),pd.DataFrame(grades),ci,sep="\n")
    prior=pd.read_csv(i.OUT/"逐条对照.csv",dtype={"video_id":str})
    overall,summary=combine(prior,s)
    i.save(overall,"两批合并验证")
    i.save(summary,"两批合并区间")
    print(overall.to_string(index=False),summary,sep="\n")


def main():
    p=argparse.ArgumentParser()
    p.add_argument("step",choices=["compare","lock","audit"])
    step=p.parse_args().step
    if step=="compare":
        compare()
    elif step=="lock":
        lock()
    else:
        audit()


if __name__=="__main__":
    main()
