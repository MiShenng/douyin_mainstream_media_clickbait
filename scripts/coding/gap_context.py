"""Low-cost second check: detect the missing slot in a story, without changing original columns."""
import argparse
import json
import re

import numpy as np
import pandas as pd

import gap_binary as b
from gap_binary import g


OUT = b.OUT/"跨年检验"
SEED = 819283
NAMES = [*b.PREVIOUS,"文案复核"]


def write(table,name):
    table.to_csv(OUT/(name+".csv"),encoding="utf-8-sig",index=False,float_format="%.10g")


def balanced(d,old):
    rng=np.random.default_rng(SEED)
    seen=set(d.loc[old,"keys"])
    rows=[]
    # Give small cells priority if the same text has appeared in multiple cells.
    blocks=d[~d["keys"].isin(seen)].groupby(["account","month"])
    for _,sub in sorted(blocks,key=lambda kv:len(kv[1])):
        for j in rng.permutation(sub.index):
            if d.at[j,"keys"] and d.at[j,"keys"] not in seen:
                seen.add(d.at[j,"keys"])
                rows.append(j)
                break
    rng.shuffle(rows)
    ix=d.loc[rows,["video_id","account","month","fold"]].rename_axis("row").reset_index()
    ix.insert(0,"id",np.arange(1,len(ix)+1))
    if (ix.duplicated(["account","month"]).any() or set(d.loc[rows,"keys"])&set(d.loc[old,"keys"])
            or d.loc[rows,"keys"].duplicated().any() or not ix.video_id.is_unique):
        raise ValueError("Overlap in audit cells")
    missing=d[["account","month"]].drop_duplicates().merge(ix[["account","month","id"]],how="left")
    return ix,missing[missing.id.isna()].drop(columns="id")


WORDS = r"(?:这么|如此|这[一两几三四五六七八九十0-9些个份番件段句话种类幕]|[一两三四五六七八九十几0-9][几大种个点项份件句番]+|这个|[他她它]的)"
NUMBERED = re.compile(
    r"(?:[这那]些|[这那此]类|[这那]几(?:个|条|种|项|类|款|句|大)?|[这那]种|[0-9一二两三四五六七八九十几]+[个项条种款类大样句]?)"
    r"(?:小|硬|新|特殊|重要|关键|生活|实用|安全|好|常见|致命|错误|相关|特别|暖心|人群的|致命的|不良|高危|危险|不文明|诈骗|错误的|呛水|健身|[“”]){0,3}"
    r"(?:句?话|(?:小)?妙招|技巧|秘诀|约定|行为|方式|标志|种情况|变化|动作|建议|疑[问点]|招|误区|骗局|陷阱|诀窍|答案|反应|声音|信号|方法|情况|人群|问题|[“]?礼物|细节|东西|做法|毛病|特征|原因|办法|步骤|症状|指标|要领|举动|表现|点意见|条建议|时刻|姿势|姿态|妙计|规划|隐患|紧急情况|提醒)")
THIS = re.compile(
    r"(?:这[些类种几]|此类|以下|下列|上述)(?:[0-9一二三四五六七八九十两]?[个类种项条款位句大]?)?"
    r"(?:人|事|话|字|词|列车|高铁|条件|领域|品种|规定|内容|信号|视频|场所|误区|规定|物品|细节|重点|方面|地方|症状|岗位|岗位|城市|区域|药|食|东西|习惯|行为|操作|车型|车次|做法|照片|考生|学校|商品|小区|群体|风险|隐患|变化|政策|行业|类型|陷阱|食物|数字|建议|专业|情形|问题|姿势|睡姿|状态|职业|动作|词语|产品|单位|业务|知识|情况|岗位|时间|人员|款项|信件|技能|材料|搭配|错误|事项)")
DRIVER = re.compile(r"谨防|注意|不要|千万|别[再忘]|切勿|避开|不得|不能|禁止|要当心|可别|学会|警惕|避险|安全|不得不|不[要能宜得享]|记住|记牢|提醒|当心|掌握|看看|必[看学]|小心|自救|方法|一定要|做好|转存|提防|尽量|有变|调整|学起来|看懂|请查收|了解一下|技巧")
MOMENT = re.compile(r"(?:一个|一份|一段|一件|一句|这个|一封|这份|这番|一番|一场|一个小|一次|一种|这颗|一个关于.{0,12}的|这[一几]|一个.{0,5}的|一份.{0,5}的|意外的?|暖心的?|特殊的?|特别的?|神秘的?|特别的|真挚的?|小小的?|好|惊人的?|不一样的).{0,7}(?:约定|愿望|心愿|请求|秘密|惊喜|礼物|好消息|发现|收获|答案|纸条|特殊任务|礼盒|小事|惊喜|东西|事情|条件|问题|决定|动作|理由|选择|真相|举动|方式|方法|绝招|心事|谜团|考验)(?:[”’]|话|了|给他|[!！。，,~…\.→↓]|$)")
DETAIL = re.compile(r"(?:公布|确定|定了|敲定|查明|公开|揭开|揭露|出炉|出来了|明确|有变|曝光|披露|来了|发布|揭晓|揭开|[。：！!]|$)")
ACTION = re.compile(r"这样(?:自救|避险|应对|答|说|处理|回应|回复|表达|救|吃|喝|干|练|拍|写|做|用|解|穿|看|反击|回答|拒绝|完成|维权|过|玩|回击|拿|买|选|防|操作|帮助|解决|开|学|洗|教|回|飞|度过|守护|拯救|对待|保护|发声|说|怼|想|设计|问|判断|解释|做成|应答|经历)|这么(?:说|吃|判|做|回|干|解|选|答|用|玩|练)|如此(?:回应|做|反击|答|说|回复|回怼)")
DELIVER = re.compile(r"^.{0,6}[：:]|[：:][^：:]{1,}|因为|原来[是，]|原因在|主要是|答案是|就是|其实是|没错|是的|并非|一查|并没有|下一秒(?:.{0,4})(?:被|就|马上)|竟是|竟然是|^(?:不|没)[能用是会有][！。]?|首先|分别|包括|一是|例如|比如|一起来[看听]看?吧$")
DEFER = re.compile(r"揭晓|揭秘|戳|告诉你|帮你|为你|给你看|教你|来听|来[看听]看?|听听|一起看|一起去|解答|答案在|答案就|给出.{0,4}答案|看这里|看视频|这么说|这样[回应做说]|详情|答疑|[→↓👇]|见视频|[.…]{2,}$")
QUESTION = re.compile(r"如何|何以|为何|为啥|为什么|怎么办|怎么样|咋办|怎么[做能会用样]|意味着什么|几何|什么样|能否|是否|哪个|哪些|哪[几天种]|有何|有多[少重]|要不要|会不会|能不能|安全吗|该不该|有无|是什么|是啥|凭什么|有多远|何时|几时|怎么回事|是谁|何处|敢不敢|咋回事|什么体验|在哪里|怎么办|是个啥|到底|真[的假]吗|多久|几[个种位]字|做对了什么|靠什么|有多[强快难厉远高深长]|靠谱吗|究竟")
CHALLENGE = re.compile(r"你.{0,7}(?:愿意|会不会|遇到|觉得|认为|看好|喜欢|支持|知道吗|还敢|会选|听过|记得|愿不愿|最想|认识|参加|怎么看|还想|又会|会怎么|家|学会了|分清|想看|想说|想要|感受|想对|认识|选|敢不敢)|评论区|投票|留言|[谁哪]的.{0,10}(?:DNA|回忆|青春)|谁[还会不敢能懂说]|哪有|谁给|难道|怎能|能不|不就是|怎么看|谁来|说说你|何尝|何必|你呢|网友[:：]|反问|哪有|凭啥|到底做错了|有目共睹|谁不|多少人的")
ANNOUNCE = re.compile(r"^(?!.*[?？]).*(?:发言人|外交部|国台办|公安|官方|国防部|海警|政府|警方|本人|当事人|中国|中方|商务部|使馆|大使馆|律师|公司|央行|有关部门|当地|发改委|发言人|部委)?(?:对此|紧急|就此|最新|作出|正面|正式)?(?:表示|通报|发布|答记者问|回应|发文|宣布|澄清|发声|提醒|职务调整|表态|致辞|发言|会见|诞生|举行|曝光|公布|通报情况)[。！!]*$")
REVEAL = re.compile(r"(?:细节|日期|时间|结果|分数线|价格|何时|真相|原因|经过|身份|答案|标准|计划|行程|录取线|办法|规则|名次|金额|路线|新规|条件|要求|名单|方案|数量|日期|费用|安排|地点|细则)(?:[正式终于现已刚刚新曝光今明日从此首度首次已经]{0,5})(?:揭晓|披露|出炉|定了|明了|来了|查清|公开|有变|官宣|曝光|确定了|查明)[。!！…→]*$|(?:披露|揭秘|揭开|还原|透[露漏]|公布|解密|揭示).{0,16}(?:过程|细节|原因|真相|主因|真实身份|答案|事情经过|内幕|后续|秘密|幕后)[”！。!…→]*$")
JUDGMENT = re.compile(r"(?:[的他她这]?(?:动作|做法|处理|反应|决定|方式|回答|回应|操作|表现|举动|表情|说的话|话语|态度)|下一秒|结局|结果|后续|真相|这[一几][幕句话]|这[番个]|一句|一番|一个动作|话语|所作所为|神操作).{0,10}(?:暖|惊|感动|一绝|萌|绝了|厉害|机智|有趣|破防|哭|泪|动容|后怕|意外|叫绝|全网|帅|气愤|笑|让人|好样|亮了|看呆|泪目|霸气|赞|妙|火了|刷屏|可爱|难忘|有爱|亮眼|心疼)")
SPOKEN = re.compile(r"[“‘][^’”]{3,}[”’]")
FILLED = re.compile(r"[:：][^？！!。]{2,}(?:[。！!]|$)|[一二三四五六七八九十]是|首先|例如|包括|分别|具体为|如下|原来是|答案是|[，,][^，。！!]{2,10}、.{1,12}[，。]|因为")


def policy(t):
    s = b.body(t)
    main = re.split(r"(?:网友|评论区|记者|编者)(?:热议|直呼|评论|说|表示|感叹)?[：:]",s)[0] or s
    q = max(main.rfind("？"),main.rfind("?"))
    after = main[q+1:] if q>=0 else ""
    bare = re.sub("^[^：:，。！]{1,8}[:：]","",main)
    if b.CLOSED.search(main) and not QUESTION.search(main):
        return -1,"尚在调查"
    if re.search(r"_{2,}|(?:结果|没想到|下[一1]秒|才知道|竟是|最后|因为|于是|谁知|真相|原来|突然)(?:却|是|竟然)?[，、]?(?:[.…]{2,}|—{2,})[！。！!]*$",main):
        return 1,"留空或截断结局"
    if q>=0 and not (main[q+1:].startswith("”") and not DEFER.search(after)):
        if (b.RHET.search(main) or CHALLENGE.search(main)) and not re.search("这样的.{1,9}你见过吗|谁才是|是怎么|如何|为什么|什么[原意]|你知道.{2,12}吗",main):
            return -1,"反问或征求意见"
        if (DELIVER.search(after) or re.match(r"^(?:今[日天晨晚]|明[日天晚]|昨[日天晚]|[周星上下][一二三四五六日午周]|[一二三四五六七八九十0-9]+(?:时|月|年|日|分|点|个)|[\u4e00-\u9fff]{1,4}[。！!]$)",after)) and not (DEFER.search(after) or re.search(r"回应|官方|解释|答复|揭晓|揭秘|见视频",after)):
            return -1,"后文作答"
        if DELIVER.search(after) and not DEFER.search(after):
            return -1,"后文作答"
        if ((QUESTION.search(main) and (len(after)<=6 or DEFER.search(after)))
                or (DEFER.search(after) and re.search("什么|哪里|谁|多少|何|多久|几|能|怎么|为啥|咋|哪些|哪位|啥|为|是否|能否|吗|没|有多|哪些",main[:q]))):
            return 1,"提出具体问题"
        if len(after)>8 and not DEFER.search(after) and re.search("一查|现场|已经|迅速|提醒|微笑|挑战|原来|竟然|发现|他[们却说]|看到|被|表示|记者|警方|走访|情况是",after):
            return -1,"已有说明"
    if REVEAL.search(main) and not FILLED.search(bare):
        return 1,"强调已知结果但未披露"
    if re.search(r"(?:[这此]一?类|这些|这几|这个|[一二三四五六七八九十0-9]{1,2}[个项条句话大点种样招类]|几个|几条|几种|几项)",main) and not re.search(r"包括|分别是|一是|二是",main):
        if (THIS.search(main) and DRIVER.search(main)) or re.search(r"(?:几|[一二三四五六七八九十0-9]{1,2})[大个项条点种样]?(?:小|生活小|生活|硬|新|重要)?(?:误区|妙招|诀窍|秘诀|技巧|信号|方法|疑问|事项|举动|秘密|陷阱|关键|做法|建议|指标|动作|条件|警示|提醒|话|要点|意见|问题|变化|接招|个字|细节|东西|行为)(?:[！。，…：?]|$)",main):
            if not re.search(r"^(?:[“‘][^’”]{2,}[”’])|(?:这些|这几|以下).{0,10}[:：].+",main):
                return 1,"未列明的具体项目"
    if re.search(r"这样(?:避险|自救|练成|处理|回复|回答|回应|做|说|吃|回|救|练|用|解决|干)|这么(?:做|回|说)|你[见听]过这样的|这样的.{1,10}你见过[吗没]|它[发放做变]出|这些话.{0,8}说过|(?:这|一)[份个种].{0,6}(?:特殊|特别|意外|神秘).{0,6}[!！。…]*$",main) and not re.search(r"这[样么].{0,5}[:：].+",main):
        return 1,"指向未说明的内容"
    if ACTION.search(main) and not FILLED.search(bare):
        return 1,"未交代的行动"
    if MOMENT.search(main) and not re.search(r"(?:原来是|就是|送上了|分别|带来[了的]?好消息[:：]|[，。]即|其中|名为|[，：:]他[们想要]|[，：:]希望|[，：:]原来|[，：:]其实)",main):
        return 1,"突出未交代的细节"
    if (re.search(r"^(?:[“‘].{2,30}[”’])?(?:这[一]?幕|看[到见]这[一]?幕).{0,9}[！!。，].{11,}|^.{16,}这[一]?幕.{0,10}(?:动容|赞|暖|惊|泪|感动)",main)
            or (SPOKEN.search(main) and re.search(r"(?:这[一番]|[一几]番|一[句席])话",main))):
        return -1,"已有叙述或引语"
    if JUDGMENT.search(main) and not re.search(r"一幕|画面|[:：].{2,}[。”！]|这句话[，。]?(?:原来|就是)|[，。].{18,}$",bare):
        return 1,"只评价未说明的行动"
    if re.search(r"(?:揭秘|揭开|深度解析|几招|原来|小技巧|答案|一个|一种|一件|秘密|叫法|真相|疑问|提示|问题|惊喜|好消息|新消息|后续|细节|约定|愿望|礼物|小妙招|秘密|心愿|悄悄话|回复|硬指标|披露|竟然|最新情况|最新进展|最新消息)[。！!…~→]*$",main) and not FILLED.search(bare):
        if re.search(r"揭秘|揭开|所谓|真相|约定|许下|心愿|愿望|问题来了|一份|一件|礼物|几[个种]|几个|[0-9一二三四五六七八九十]个|惊喜|这些|这么多|这几|[一几]封|[三几]大|好消息|传来最新|最新情况|最新进展|秘密",main):
            return 1,"指向关键内容"
    if q<0 and (ANNOUNCE.search(main) or re.search(r"^(?:商务部|外交部|国台办|国防部|政府|官方|当地|中国|使馆|警方)(?:回应|介绍|发布|发言)|^.{0,16}(?:(?:通报|回应|表示|声明|说|介绍|提醒|称|指出|明确|就是)[：:])",main)):
        return -1,"一般通报或已给回应"
    if not QUESTION.search(main) and (q>=0 and (CHALLENGE.search(s) or after.startswith("”")) or b.RHET.search(s)):
        return -1,"引语或反问"
    if re.search("真相|答案|回应|结果|一幕|随后|没想到",main) and q<0 and (FILLED.search(main) or re.search(r"没想到.{5,}[。！!]|遭遇.{5,}[。！!]",main)):
        return -1,"结果已经说清"
    if re.search(r"为何|如何|何以|怎样|有多|为什么|怎么|何时|什么|为啥|谁是|何处|怎么回事",main) and not re.search(r"[:：].{1,12}$|怎么.*[！]$|如何[看评]|记者[：:]|[?？]”|[。！？].{10,}$|希望|称|就是|原因是|因为|其实|都没有|我们|不是|无论|不论|不管|有多好|叫什么|知道吗|是谁的",main):
        return 1,"隐含具体问题"
    return 0,"沿用上版"


def decide(old,titles):
    changes = [policy(text) for text in titles]
    action = np.array([a for a,_ in changes])
    new = np.where(action==0,old,action>0).astype(int)
    return new,[k for _,k in changes]


def prepare():
    d,z=b.read_data()
    OUT.mkdir(exist_ok=True)
    if (OUT/"判读.txt").exists():
        raise ValueError("Validation already underway")
    prior=pd.read_csv(b.OUT/"独立抽样核查.csv",dtype={"video_id":str})
    locked=pd.read_csv(b.OUT/"锁定预测.csv",dtype={"video_id":str})
    if (len(prior)!=b.N or not prior[["row","video_id"]].equals(locked[["row","video_id"]])
            or not np.array_equal(d.loc[prior.row,"video_id"],prior.video_id)):
        raise ValueError("Prior audit alignment")
    used=np.r_[z.row,prior.row]
    ix,miss=balanced(d,used)
    eligible=d[~d["keys"].isin(set(d.loc[used,"keys"])|{""})].groupby(["account","month"]).size()
    if any((a,m) in eligible.index for a,m in miss.values):
        raise ValueError("Available group was omitted")
    if len(ix)+len(miss)!=665:
        raise ValueError("Account calendar")
    for col,key in zip(b.PREVIOUS,["gap_any","retry_any"]):
        ix[col]=d.loc[ix.row,key].values
    ix["文案复核"],ix["依据"]=decide(ix["第二轮"].values,d.loc[ix.row,"caption"].values)
    write(ix,"冻结预测")
    write(miss,"抽尽的账号月")
    dev=z.loc[z.source.isin(b.DEV),["row","refany","source"]].rename(columns={"refany":"y"})
    dev=pd.concat([dev,prior[["row","y"]].assign(source="诊断770")],ignore_index=True)
    dev["上一轮"]=d.loc[dev.row,"retry_any"].values
    dev["文案复核"],_=decide(dev["上一轮"],d.loc[dev.row,"caption"].values)
    perf=pd.DataFrame([dict(sample=k,method=col,**b.metric(block,block[col])) for k,block in dev.groupby("source") for col in ("上一轮","文案复核")])
    write(perf,"旧样本诊断")
    print(perf.to_string(index=False),len(ix),miss,sep="\n")
    (OUT/"盲样.tsv").write_text("".join(f"{i}\t{d.at[j,'caption']}\n" for i,j in zip(ix.id,ix.row)))
    lock={p:g.digest(OUT/p) for p in ("盲样.tsv","冻结预测.csv","旧样本诊断.csv")}
    (OUT/"方案.json").write_text(json.dumps(lock,ensure_ascii=False))
    print("selection",g.digest(OUT/"方案.json"))


def workload(s,other):
    base=s["第二轮"]
    review=base.ne(s[other])
    wrong=base.ne(s.y)
    missed=(s.y==1)&(base==0)
    # Optimistic bound with respect to the single audit, not an evaluated classifier.
    perfect=base.where(~review,s.y)
    return dict(other=other,n=len(s),review=int(review.sum()),fraction=review.mean(),
                errors=int(wrong.sum()),in_review=int((review&wrong).sum()),
                outside=int((~review&wrong).sum()),missed_outside=int((~review&missed).sum()),
                new_errors=int((review&~wrong).sum()),ideal_f1=b.metric(s,perfect)["f1"])


def by_question(s,sample):
    flag=s.caption.str.contains(r"[?？]")
    return [dict(sample=sample,has_question_mark=q,**b.metric(part,part["第二轮"]))
            for q,part in s.groupby(flag)]


def audit():
    plan=OUT/"方案.json"
    if g.digest(plan)!="879daa22e3567a99af8831e835c3b02188e2e3acb0007a66c8f3bdf54ad6c1d6":
        raise ValueError("Changed audit plan")
    for f,sha in json.loads(plan.read_text()).items():
        if g.digest(OUT/f)!=sha:
            raise ValueError(f"Changed after selection: {f}")
    s=pd.read_csv(OUT/"冻结预测.csv",dtype={"video_id":str})
    blind=pd.read_csv(OUT/"盲样.tsv",sep="\t",names=["id","caption"],quoting=3,keep_default_na=False)
    if (len(s)!=663 or not s.id.equals(blind.id) or not s.video_id.is_unique
            or not np.array_equal(s.id,np.arange(1,len(s)+1)) or s.duplicated(["account","month"]).any()
            or not s[NAMES].isin([0,1]).all().all()):
        raise ValueError("Invalid predictions or identifiers")
    s["grade"]=g.parse((OUT/"判读.txt").read_text(),len(s))
    if not s.grade.isin([0,1,2]).all():
        raise ValueError("Every row needs a grade")
    s["y"]=(s.grade>0).astype(int)
    s["caption"]=blind.caption.str.replace(r"^(\s*[=+@-])",r"'\1",regex=True)
    s["error"]=np.select([(s.y==1)&(s["文案复核"]==0),(s.y==0)&(s["文案复核"]==1)],
                         ["漏报","误报"],default="一致")
    stats=pd.DataFrame([dict(method=name,**b.metric(s,s[name])) for name in NAMES])
    # Keep all outlets from the same month together in each bootstrap draw.
    ci=b.intervals(s.assign(account="all"),"文案复核")
    grades=s.groupby("grade")[NAMES].sum()
    grades.insert(0,"n",s.groupby("grade").size())
    first=pd.read_csv(b.OUT/"独立抽样核查.csv",dtype={"video_id":str},keep_default_na=False)
    if len(first)!=b.N or set(first.video_id)&set(s.video_id):
        raise ValueError("Invalid first audit")
    budget=pd.DataFrame([dict(sample=k,**workload(t,n))
        for k,t,alt in (("2026",first,"语境修正"),("跨年",s,"文案复核")) for n in ["第一轮",alt]])
    write(s,"逐条核查")
    write(s[s.error!="一致"],"核查分歧")
    write(stats,"单轮验证")
    write(ci,"配对区间")
    write(grades.reset_index(),"分级检出")
    write(budget,"分歧复核量")
    write(pd.DataFrame(by_question(first,"2026")+by_question(s,"跨年")),"旧二版问号诊断")
    print(stats.to_string(index=False),ci,grades,budget.to_string(index=False),sep="\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=["prepare","audit"])
    args=parser.parse_args()
    if args.step=="prepare":
        prepare()
    else:
        audit()


if __name__=="__main__":
    main()
