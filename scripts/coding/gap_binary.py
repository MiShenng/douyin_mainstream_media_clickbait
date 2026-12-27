"""Local binary training, model selection and one-pass caption audit."""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit,logit
from scipy.sparse import csr_matrix,hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import precision_recall_fscore_support
from threadpoolctl import threadpool_limits

import gap3 as g
import gap_retry as r

OUT = r.OUT.parent/"七家缺口低成本验证_201901-202611"
SEED = 271229
PER_CELL = 10
N = 77*PER_CELL
PREVIOUS = ("第一轮","第二轮")
METHODS = ("结构树","句向量线性","结构融合","跨模型融合","二阶校准","语境修正","语境融合")
DEV = ("test2026","fresh")


def save(df, name):
    df.to_csv(OUT/(name+".csv"),encoding="utf-8-sig",float_format="%.10g",index=False)


def read_data():
    d,z = g.load_panel()
    new = r.new_labels(r.make_input(d,z))
    fields = ["row","video_id","source","fold","ref3","refany"]
    z = pd.concat([z.rename(columns={"role":"source"})[fields],new[fields]],ignore_index=True)
    prev = pd.read_csv(r.OUT/"模型数据.csv",usecols=["video_id","retry_any","retry3","r0","fold","gap3","p0","gap_any"],
                       dtype={"video_id":str})
    if (not d[["video_id","fold"]].equals(prev[["video_id","fold"]])
            or not np.array_equal(d.loc[z.row,"video_id"],z.video_id)
            or not np.array_equal(d.loc[z.row,"fold"],z.fold)
            or not z.row.is_unique or not np.array_equal(d.loc[z.row,"month"].ge("2026-01"),z.source.isin(DEV))):
        raise ValueError("Misaligned labels")
    d["keys"] = d.caption.map(lambda t:g.normalize(g.clean_text(t) or t))
    return pd.concat([d,prev.drop(columns=["video_id","fold"])],axis=1),z


def draw(d,z,count=PER_CELL):
    used = set(d.loc[z.row,"keys"])
    rng = np.random.default_rng(SEED)
    selected = []
    for key,block in d[d.month>="2026-01"].groupby(["account","month"],sort=True):
        remaining=count
        for j in rng.permutation(block.index):
            text = d.at[j,"keys"]
            if text and text not in used:
                selected.append(j)
                used.add(text)
                remaining-=1
                if not remaining:
                    break
        if remaining:
            raise ValueError(f"Insufficient distinct captions {key}")
    rng.shuffle(selected)
    ix = d.loc[selected,["video_id","month","account","fold"]].rename_axis("row").reset_index()
    ix["id"]=np.arange(1,len(ix)+1)
    return ix


CLOSED = re.compile(r"(?:原因|情况|详情|真相|信息|起因|案情|结果).{0,12}(?:尚不|调查中|排查|尚未|暂未|仍在|正在|待查|核查|不明|有待|调查处理|未知)|(?:具体|详细).{0,5}待.{0,4}调查|尚无定论")
OPEN = re.compile(r"你.{0,5}(?:愿意|还敢|遇到|听过|见过|经历过|喜欢|想对|在意|最想|心中|支持|认同|同意|觉得|认为|还记得|看过|怎么看|选谁|选择|学会了|会不会|想不想|准备好|会怎么|知道吗|知道几个|家乡)|留言|分享.{0,4}(?:你|一下)|评论区|来投票|你呢|认出来了吗|学会了吗|你会|你敢|想说什么|懂了吗|你还记得|了解吗|见识过吗")
RHET = re.compile(r"谁(?:说|能不|不|懂|还|会不)|难道|何尝|有目共睹|怎么能|哪里是|多少人(?:的|还)|怎能|怎会|有什么资格|何来|还有谁|谁给|做错了什么|岂|不香吗|谁不爱|可曾|何以为家")
ASK = re.compile(r"何以|怎样|如何|哪[几些个里位种]|\b为啥|何时|为何|缘何|为什么|意味着|何在|多少|怎么样|怎么|有何|有多|怎么办|能否|是否|靠谱吗|是什么|是谁|谁在|何处|什么|咋|干啥|啥意思|啥样|哪儿|可否|多久|几个|能不能|谁是|啥事|几何|何种|谁将|哪里|哪天|哪款|为何|要不要|区别在哪|是啥|影响吗|有关吗|能.{0,6}吗|？|[?]")
TEASER = re.compile(r"揭秘|揭晓|揭开|答案|背后的故事|真相|没想到|结局|结果却|没料到|殊不知|反转|出乎|亮了|万万|下[一1]秒|后续|竟是|竟然是|究竟|意想不到|到底|竟因|原来是因为|看完.{0,5}才|看哭|惊喜|意外收获|反应|惊艳了|秘密")
UNRESOLVED = re.compile(r"(?:这|那|一|几|他的|她的|他们的|小伙的|男子的|女子的|网友的|[方人的]的|个|位|份|个小|个大|个暖心|特殊的|特别的|最后的|意想不到的|暖心的|特殊|特别|一句|这番|这一|这个|这样|对此|竟然|这个小|这个暖心)(?:个|一|几|段|番|句话|句|些|份|件|种|个小|么|串|样|招|名|幕|名特殊的|个特别的)?(?:动作|行动|举动|办法|叮嘱|细节|手势|话|决定|做法|反应|约定|理由|解释|瞬间|操作|选择|答案|回答|回复|方式|秘密|后续|对话|变化|东西|行为|收获|句话|物品|手段|承诺|发现|事|[“]?礼物|惊喜|安排|表情|手法|故事|本领|问题|提醒|情况|经历|环节|村民|面孔|原因|要求|绝招|问题|信|现象)")
HOW = re.compile(r"这[样么](?:[做说答回练干玩用看解送练应吃表反称把写拒]|处理|操作|回应|回答|发声|评价|告诉|解决|提醒|对待|回复|反驳|解释|建议)|如此[做说答回]|[那这]一[招句话]|只[说做用]了?[一1][个句件]|(?:他|她|大家|孩子|对方|男孩|女子|网友|小伙|妈妈|民警|医生|老师)(?:的|说的|做的)(?:回应|回答|反应|话|选择|举动|做法|动作|办法|操作)")
LIST = re.compile(r"(?:这|记住|看准|注意|掌握|牢记|有|做到|知道|不能|学会|[快来]看|教你|[要需]懂|牢记这|警惕|小心|学会这|千万别|如何防|了解这|[提建]醒)?[1-9一二三四五六七八九十两]{1,2}(?:[大个项种条])?(?:要点|细节|动作|方式|步|秘诀|类人|人群|点|方面|误区|方法|招|个字|件事|件|宜|忌|样东西|变化|问题|提醒|信号|技巧|建议|措施|症状|重点|关键|规律|个小妙招|种情况)|这些(?:[行动方情人信事问误食做细招变东规]|方面|地方|地方|措施)|此类(?:情况|人群)|哪几")
EVAL = re.compile(r"让人|震惊|暖[了心]|惊[呆喜艳险]|后怕|破防|吓|意外|瞬间|笑|震撼|气哭|看哭|真没想到|感[人动]|一绝|意料|出乎|直呼|忍不住|反转|最[后终]|泪[目水]|整哭")
AUTH = re.compile(r"回应|答记者问|发言人|回答|发声|披露|公布|通报|介绍|警告|提醒|表态|解释|解答|澄清|透露|明确|回应来了|回应[了啦]")
GIVE = re.compile(r"答案(?:是|为|就|在)|原因[就竟]?(?:是|在于|有)|因为|原来(?:是|，)|分别[是为]|回应[：:]|表示[：:]|称[：:]|介绍[：:]|指出[：:]|是由于|提醒[：:]|比如|这是由于|其实|正是|因此|得益于|正因为|对此表示|一是|二是|首先|一句话[：:]|他说[：:]|发现[：:]|第一[，、]|[@]?记者[：:]|答[：:]")
LEAD = re.compile(r"来看|一起来|听听|带你|看完|看视频|测给|告诉你|解读|划重点|揭秘|戳|来听|看这里|来看看|一起[去看]|看完|看懂|不妨|解答|答案来了|点开|听[他她]|[↓👇→]|见视频")
MISSING = re.compile(r"(?:\.{3,}|…+|[↓→👇]+)\s*[!！。~]*$|(?:结局|真相|结果|随后|后来|原来|竟是|竟然|答案|后续|想不到|下一秒|没想到|动作|回应来了|一绝|小秘密)[了啦呢]?[。！!]*$")
QUOTE = re.compile(r"[“「‘][^”’」]{2,60}[”’」]")
END = re.compile(r"(.{0,10}?(?:下[一1]秒|没想到|原来是因为|结果却|没料到|最后却|谁知|一看|竟然|随后|突然|殊不知)(?:[，、。！! ]?)(?:\.{3,}|…+|[↓→👇]))")
PLAIN = re.compile(r"^(?:.{0,35}(?:外交部|国防部|商务部|发言人|国务院|朝方|中方|美方|官方|警方|使馆|官宣|部门|媒体|政府|当地|公安|领馆|专家|现场|国台办|伊朗|中使馆|中国|大使馆|本人|当事人|俄方|律师|涉事方|法院))?.{0,36}(?:回应|发声|表态|通报|答记者问|提示|提醒|发布会|消息|宣布|调查|发布|发文|表示|声明|作出回应|致辞|进展|紧急提醒|介绍|报道)[了！!。]*$")
PRAISE = re.compile(r"(?:的|[一这个番])(?:[话句举行说回做答手动]|行为|选择|方式|应对|做法|操作|回复|动作|反应|表现|回应|处理|话语|细节|后续|决定).{0,8}(?:让人|暖|惊|整哭|动容|令人|网友|赞|感动|爆笑|一绝|厉害|救[了下]|亮了)")
REPORT = re.compile(r"通报|近日|当地时间|记者|发布|会议|宣布|报道|获悉|明确|称|新华社|据悉|发生|数据显示|调查|出台|外交部|国防部|商务部")
EXPLICIT = re.compile(r"为什么|为啥|为何|究竟|何以|缘何|怎样|怎么|如何|几何|有多|意味着什么|能否|有何|背后有|有哪些|哪[个些种]|多少|何时|有多|何在|什么样|是谁|啥[意思事]|怎么办|什么情况|是什么|何处|干啥|传言.{0,8}吗|能不能")
TRAILER = re.compile(r"[\(（](?:[^\(（\)）]{0,15}(?:记者|视频来源|编辑|作者|通讯员|拍摄|来源|制作|剪辑))[^（）()]{0,100}[\)）]")
PATTERNS = [CLOSED,OPEN,RHET,ASK,TEASER,UNRESOLVED,HOW,LIST,EVAL,AUTH,GIVE,LEAD,MISSING,QUOTE,END,PLAIN,PRAISE,REPORT,EXPLICIT]


def body(t):
    raw = TRAILER.sub("",t).strip()
    front = re.sub(r"^(?:#(?:媒体精选计划|媒体原创|抖音热点)\s*)+","",raw)
    no_tags = re.sub(r"(?:\s+#[^#\s？?：:。！!，,]{1,14})+\s*$","",front)
    cleaned = g.clean_text(no_tags)
    return re.sub(r"\s+","",cleaned if len(cleaned)>=5 else g.clean_text(t) or t).strip("# ")


def domain(t):
    """Directional adjustment to binary evidence, separate from the trained classifier."""
    s = body(t)
    q = max(s.rfind("？"),s.rfind("?"))
    answer = s[q+1:] if q>=0 else s
    asked = bool(ASK.search(s))
    if CLOSED.search(s) and not EXPLICIT.search(s):
        return -4.
    if not asked and re.search(r"(?:发言人|部门|政府|使馆|外交部|国防部|商务部|中方|警方|国台办|有关部门|当地|领馆|官方)(?:就此|作出|对此|紧急|最新|正式)?(?:发声|回应|答记者问|致辞|表态|提醒)[!！。]*$",s):
        return -2.8
    if q>=0 and (GIVE.search(answer) or re.search(r"[:：].{1,35}$|一查竟是|原来是|仔细一看|警惕骗局|其实是|竟然是|竟是|^(?:没错|没有|不是|当然|不可以|可以|是的)[！!。]*$",answer)):
        return -3.0
    if RHET.search(s) or re.search(r"(?:你|您)(?:还|都|也|曾|是否)?(?:敢|遇到|听过|见过|试过|喜欢|支持|觉得|知道吗|会选|选谁|会不会|会怎么|会投诉|想说|还记得|怎么看|认为|愿意|准备好)|谁的DNA|这不就是|难道|多少人的|谁还没|谁给.*勇气|你们呢|你怎么看",s):
        return -2.3 if not EXPLICIT.search(s) or RHET.search(s) else 0.
    if END.search(s) or re.search(r"_{2,}|(?:说|是|了|到|在|为|叫)[—]{2,}[。!！]*$",s):
        return 3.4
    if re.search(r"(?:结果|结局|后续|真相|话语|做法|反应|一句话|一番话|说的话|原来|意外收获|回答|举动|方式|操作|手势).{0,8}(?:惊[艳呆]|后怕|意外|没想到|暖|绝了|一绝|整哭|亮了|让人|泪目|好笑|太帅|大笑|忍不住|哭了|惊喜|感人|……|太可爱)",s) and not re.search("回应[:：]|[“‘][^”’]{4,}[”’].{0,6}话",s):
        return 2.2
    if re.search(r"(?:小心|这些|此类|记住|只有|注意|避开|千万|远离|提防|掌握|牢记|警惕|教你|留意|遇到|不得有).{0,6}(?:[几这一二三四五六七八九十1-9][大小种件个样项]?|此类)(?:方法|话|招|点|技巧|变化|方式|样东西|事|行为|症状|问题|误区|情况|品种|陷阱|信号|做法|措施|动作)|(?:这几|这些|这三|这四|这五|此类)(?:行为|方法|陷阱|情况|人群|动作|事|做法|信号|错误|方式|东西)",s) and not GIVE.search(s):
        return 2.3
    if re.search(r"(?:这[样么][做说答]|一个约定|[一特]份?特别的|一个.{0,6}愿望|说的[几这]句话|[一几两三]句话|最新进展|最新情况|意外收获|一个秘密|一个小秘密|[一二三四五六七八九几]样东西|[“”]?礼物[”]?|主因[”]?|事件真相|时间定了|时间公布|怎么回事儿?|有趣一幕)[^:：？?。]{0,11}[。.！!…↓→]*$",s) and not GIVE.search(s):
        return 1.9
    if re.search(r"(?:为什么|为何|何以|能否|如何|怎么回事|何时|会是什么|有哪些|有多|意味着什么|需要多久|还能.*多久|是什么原因|谁是|哪[几些位])[^\s，：:。]{0,14}[？?。!！]*$",s) and not OPEN.search(s):
        return 1.
    return 0.


def features(t):
    s = body(t)
    flags = [bool(p.search(s)) for p in PATTERNS]
    q = max(s.rfind("？"),s.rfind("?"))
    after = s[q+1:] if q>=0 else ""
    tail = s[-22:]
    words = re.split("[，,。；！!？?：:、]",s)
    last = next((x for x in reversed(words) if x),"")
    noquote = QUOTE.sub("",s)
    cue = list(ASK.finditer(s))
    rest = s[cue[-1].end():] if cue else ""
    if q<0 and cue:
        after=rest
    hint = bool(UNRESOLVED.search(s) or HOW.search(s) or LIST.search(s) or PRAISE.search(s))
    answer = bool(GIVE.search(after) or re.search("[:：][^:：]{2,}",after))
    tease = bool(LEAD.search(after) or TEASER.search(after) or HOW.search(after))
    plain = flags[15] and not cue and not hint
    detail = bool(TEASER.search(tail) and EVAL.search(tail))
    quoted_question = q>=0 and not re.search("[？?]",noquote)
    inquiry = bool(EXPLICIT.search(noquote))
    gapq = bool(cue and (not after or len(after)<7 or tease) and not (flags[1] or flags[2] or answer))
    deferred = bool(re.search(r"(?:[这那]一幕|结局|结果|后续|竟然|最后|接下来|随后|[这那]一|同事的|接下去|谁知|下一秒|[这那]个|意外|突然|亮点|救命|说的话|原来|一看|诞生|这一刻|惊喜|一份|特殊|有个|一句|一番|一段|一件|一个|反应|回复|反转|转折|发现|你看|提到|做法)",tail))
    extras = [
        q>=0, q>=0 and not after,q>=0 and len(after)<=8,q>=0 and len(after)>=12,
        quoted_question,inquiry,answer,tease,gapq,gapq and inquiry,
        q>=0 and (answer or flags[1] or flags[2] or quoted_question),
        bool(re.search(r"(?:谁|哪.|怎么|如何|为何|是什么|什么|有多|原来|究竟|结果|竟是|下一秒|反应|何时|多少|能否|干啥|啥|怎样|怎么回事|何以|是否|有何)[^，,。!！]{0,15}$",tail)),
        bool(re.search(r"什么|怎么|怎样|如何|为何|有多",last)),
        bool(re.search("[？?].*[？?]",s)),bool(re.search(r"^.{0,9}(?:你|您).{0,12}[？?]",s)),
        bool(re.search(r"回应|答复|回答|这样说|这么说|给出|回复",after)),
        bool(re.search(r"^.{0,4}(?:有|不|没|是|会|要|能|别|据|原来|可|为|在|他|她|已|因为)",after)),
        hint, hint and not flags[10], hint and not bool(QUOTE.search(s)),hint and flags[8],
        bool(UNRESOLVED.search(tail)),bool(HOW.search(tail)),bool(TEASER.search(last)),
        bool(LIST.search(last)),bool(MISSING.search(last)),deferred,detail,detail and not flags[10],
        bool(re.search(r"(?:结局|结果|反应|后续|[做说]法|答案|回答|一幕).{0,6}(?:惊|暖|哭|动|可爱|亮|泪|笑|意外|爱|让|绝|感人|赞|爆|厉害|震)",s)),
        bool(re.search(r"来[看听]|听听|戳|点开|告诉你|教你|去看|带你",s) and cue),
        bool(re.search(r"(?:时间|日期|规则|标准|日程|名单|安排|分数线|结果|原因|考题|真相|价格|新规|答案|路线|详情|金额|命运|处罚|细节).{0,6}(?:明确|官宣|确定|定了|出炉|公布|敲定|揭晓|查明|来了|披露|曝光)[！!。]*$",s)),
        bool(re.search(r"(?:透露|披露|公开|讲述|宣布|曝光|揭秘|揭露|介绍|还原|发现).{0,16}(?:细节|原因|主因|真相|背后|秘诀|秘密|幕后|答案|办法|原因|方法|故事|安排|技巧|经过|身份)[”！!。]*$",s)),
        bool(re.search(r"[这那]一幕.{0,10}(?:暖|好|帅|美|可爱|点赞|感人|感动|泪|惊)",s) and len(s)>20),
        bool(re.search(r"这[些类种]|这样|这么",s) and not flags[10]),
        bool(re.search(r"(?:这[些几]|[一二三四五六七八九十1-9]个).{0,6}(?:[要需注]|不能|千万|别|不得|别碰|需注意)",s)),
        bool(re.search(r"[：:][^：:]{2,}$",s)),plain,
        bool(re.search("[:：].{0,8}(?:没|是|不|有|不能|无|会|将|要|已|应该|坚决|说明)",s)),
        bool(re.search(r"作为|建议|注意|警惕|不要|切勿|不可|千万|转发|提醒|赶紧|收好|收藏",s)),
        bool(re.search(r"^#|#.*[？?]",t)),
        bool(re.search(r"[.]{3}|…|→|↓|👇",s)),bool(re.search(r"(?:因为|真相|原来|竟然|结果|没想到|转折|最后|竟是|原来是因为|下[一1]秒|结局).{0,3}(?:……|\.{3}|…|→|↓)",s)),
        bool(re.search(r"[“‘][^”’]{0,8}[”’]$",s)),
        bool(re.search("你知道|你见过|你听说|你还记得|见过吗|认识吗|谁敢|还记得吗",s)) and not inquiry,
        bool(re.search("是种什么体验|是一种怎样|到底|真相|如何做到|怎么回事|为什么|有什么|何以",s)),
        q>=0 and flags[9] and not answer,
        flags[3] and not flags[1] and not flags[2] and not quoted_question and not answer,
        bool(re.search(r"这[样么].{0,6}(?:暖|救|惊|哭|温|笑|帅|回复|回应|操作|做|练|玩|用|答|说)",s)),
        bool(re.search(r"(?:提醒|警惕|消息|揭秘|原来|这样|因为|动作|举动|只有|说|一句|下一秒|突然)[：:，,]?$",s)),
    ]
    values = [min(len(x),80)/35 for x in [s,last,after,rest,noquote]]
    return np.asarray([*flags,*extras,*values],dtype=np.float32)


def model_data(d,z,ix):
    rows = np.r_[z.row.values,ix.row.values]
    if not pd.Index(rows).is_unique:
        raise ValueError("Repeated row")
    with np.load(g.PREV/"vectors.npz") as a:
        if not np.array_equal(a["ids"],d.video_id):
            raise ValueError("Vector order mismatch")
        v = a["v"][rows]
    titles = d.caption.values[rows]
    s = np.stack([features(t) for t in titles])
    prev = d.iloc[rows]
    p = np.column_stack((1-prev.p0,1-prev.r0,prev.gap_score,prev.gap_score_base,prev.gap_score_neural))
    old = np.clip(logit(np.clip(p,1e-6,1-1e-6)),-6,6)
    x = np.hstack([s,g.features(titles)])
    truth = np.r_[z.refany.values,np.full(len(ix),np.nan)]
    origin = np.r_[z.source.values,["audit"]*len(ix)]
    joined = pd.DataFrame(dict(row=rows,y=truth,source=origin,fold=prev.fold.values,
                           previous=prev.gap_any.values,retry=prev.retry_any.values))
    joined["regular"] = joined.source.isin(g.ROLES)
    return joined,(v,titles,s,x,old)


def raw_models(arr,train,test,table):
    v,text,s,x,old = arr
    y = table.y.values[train].astype(int)
    # Enrichment was based on text. Limit how heavily it defines ordinary text boundaries.
    w = np.where(table.regular.values[train],1.,.65)
    tree = HistGradientBoostingClassifier(max_iter=135,min_samples_leaf=10,l2_regularization=1.2,
        max_leaf_nodes=8,learning_rate=.067,early_stopping=False,random_state=SEED)
    tree.fit(x[train],y,sample_weight=w)
    h = tree.decision_function(x[test])
    tf = TfidfVectorizer(analyzer="char",ngram_range=(1,3),min_df=2,sublinear_tf=True,dtype=np.float32)
    strings = np.array([body(t) for t in text])
    tf.fit(strings[train])
    def make(i):
        return hstack([csr_matrix(x[i]*.6),csr_matrix(v[i]*1.65),tf.transform(strings[i])*1.25],format="csr")
    linear = LogisticRegression(C=1.4,max_iter=800).fit(make(train),y,sample_weight=w)
    l = linear.decision_function(make(test))
    combined = .62*h+.38*l
    mix = .72*combined+.16*old[test,0]+.12*old[test,1]
    # Only previously out-of-fold predictions are used as extra features.
    stack = np.hstack((s,old*.41))
    meta = LogisticRegression(C=.6,max_iter=600).fit(stack[train],y,sample_weight=w)
    m = meta.decision_function(stack[test])
    bias=np.array([domain(t) for t in text[test]])
    return np.column_stack((h,l,combined,mix,.6*m+.4*combined,mix+bias,.5*m+.5*combined+bias))


def balanced_cut(y,p):
    cuts = np.arange(10,81)/100
    pred = p[:,None]>=cuts
    tp = (pred & (y[:,None]==1)).sum(0)
    prec = tp/np.maximum(1,pred.sum(0))
    rec = tp/np.maximum(1,y.sum())
    f1 = 2*tp/np.maximum(1,y.sum()+pred.sum(0))
    objective=f1-.5*np.maximum(.60-prec,0)-.5*np.maximum(.60-rec,0)
    return float(cuts[objective.argmax()])


def metric(s,decision):
    y = s["y"].values
    use = np.isfinite(y)
    truth,pred = y[use].astype(int),np.asarray(decision)[use].astype(int)
    precision,recall,f1,_=precision_recall_fscore_support(truth,pred,average="binary",zero_division=0)
    tp=int((truth*pred).sum())
    return dict(n=len(truth),positive=int(truth.sum()),flagged=int(pred.sum()),tp=tp,fp=int(pred.sum()-tp),
        fn=int(truth.sum()-tp),precision=precision,recall=recall,f1=f1,
        passed=bool(f1>=.7 and precision>=.6 and recall>=.6))


def cuts_and_scores(train,raw,query):
    params=[]
    scores=[]
    for j,name in enumerate(METHODS):
        y = train.y.values
        cal = LogisticRegression(C=2,max_iter=500).fit(raw[:,[j]],y)
        a,b=cal.coef_[0,0],cal.intercept_[0]
        cut=balanced_cut(y,expit(a*raw[:,j]+b))
        params.append(dict(method=name,slope=a,intercept=b,cut=cut))
        scores.append(expit(a*query[:,j]+b))
    return params,np.column_stack(scores)


def training_mask(table):
    return (~table.source.isin([*DEV,"audit"]) & table.y.notna()).values


def compare(table,arr):
    regular = table.regular.values & table.y.notna().values
    train = training_mask(table)
    old_dev = table.source.isin(DEV).values
    audit = table.source.eq("audit").values
    folds = table.fold.values
    raw = np.full((len(table),len(METHODS)),np.nan)
    ids = np.flatnonzero(old_dev|audit)
    with threadpool_limits(limits=2):
        for k in range(5):
            fit = np.flatnonzero(train & (folds!=k))
            out = np.flatnonzero(regular & (folds==k))
            raw[out]=raw_models(arr,fit,out,table)
        raw[ids]=raw_models(arr,np.flatnonzero(train),ids,table)
    cal,pr = cuts_and_scores(table[regular],raw[regular],raw[ids])
    if not np.isfinite(pr).all():
        raise ValueError("Nonfinite predictions")
    frame=table.iloc[ids].copy()
    frame[PREVIOUS[0]]=frame.previous
    frame[PREVIOUS[1]]=frame.retry
    for j,name in enumerate(METHODS):
        frame[name]=(pr[:,j]>=cal[j]["cut"]).astype(int)
        frame[name+"_score"]=pr[:,j]
    results=[]
    for tag in [*DEV,"两批合计"]:
        part=frame[frame.source.isin(DEV) if tag=="两批合计" else frame.source.eq(tag)]
        for name in [*PREVIOUS,*METHODS]:
            results.append(dict(sample=tag,method=name,**metric(part,part[name])))
    perf=pd.DataFrame(results)
    best=perf[(perf["sample"]=="两批合计")&perf.method.isin(METHODS)].copy()
    best["balance"] = best.f1-.5*(.6-best.precision).clip(lower=0)-.5*(.6-best.recall).clip(lower=0)
    return frame,perf,cal,best.sort_values("balance",ascending=False,kind="stable").iloc[0].method


def develop(d,z):
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/"盲读.txt").exists():
        raise ValueError("Evaluation already started; keep frozen selection")
    ix = draw(d,z)
    if len(ix)!=N or ix.groupby(["account","month"]).ngroups!=77 or ix.groupby(["account","month"]).size().ne(PER_CELL).any():
        raise ValueError("Incorrect coverage")
    table,arr=model_data(d,z,ix)
    frame,perf,cal,best=compare(table,arr)
    print(perf.to_string(index=False),"\nPreferred",best,flush=True)
    save(perf,"开发比较")
    save(pd.DataFrame(cal),"校准")
    dev = frame[frame.source.isin(DEV)].copy()
    dev["caption"]=d.caption.values[dev.row]
    dev.loc[d.escaped.values[dev.row]==1,"caption"]="'"+dev.loc[d.escaped.values[dev.row]==1,"caption"]
    save(dev,"开发诊断")
    sample = ix.merge(frame[frame.source=="audit"].drop(columns=["source","fold","regular","y"]),on="row",
                      how="left",validate="one_to_one")
    if sample.isna().any().any():
        raise ValueError("Incomplete audit")
    save(sample,"锁定预测")
    text="".join(f"{i}\t{d.at[k,'caption']}\n" for i,k in zip(ix.id,ix.row))
    (OUT/"盲样.tsv").write_text(text)
    lock={"method":best,"hashes":{p:g.digest(OUT/p) for p in ("盲样.tsv","锁定预测.csv","校准.csv","开发比较.csv")}}
    (OUT/"选型.json").write_text(json.dumps(lock,ensure_ascii=False,indent=2))
    print("Selection fingerprint",g.digest(OUT/"选型.json"),flush=True)


def intervals(s,method):
    """Pairwise differences conditional on the locked classifiers, by account month."""
    cells = list(s.groupby(["account","month"],sort=True).indices.values())
    rng = np.random.default_rng(SEED)
    picks = rng.integers(0,len(cells),size=(5000,len(cells)))
    y = s.y.values.astype(bool)
    result=[]
    scores={}
    for name in [*PREVIOUS,method]:
        pred=s[name].values.astype(bool)
        sums = np.column_stack((pred & y,pred,y))
        groups=np.stack([sums[idx].sum(axis=0) for idx in cells])
        res=groups[picks].sum(axis=1)
        scores[name]=2*res[:,0]/np.maximum(res[:,1]+res[:,2],1)
    for name in PREVIOUS:
        scores[method+"减"+name]=scores[method]-scores[name]
    for name,v in scores.items():
        lo,hi=np.quantile(v,[.025,.975])
        result.append(dict(method=name,lo=lo,hi=hi))
    return pd.DataFrame(result)


def audit():
    lock=OUT/"选型.json"
    if g.digest(lock)!="6365e92d32c8e063799df250936223b10c2be300e6caf7f92df4db8609c161f9":
        raise ValueError("The locked selection has changed")
    decision=json.loads(lock.read_text())
    for f,sha in decision["hashes"].items():
        if g.digest(OUT/f)!=sha:
            raise ValueError(f"Changed after selection: {f}")
    method=decision["method"]
    s=pd.read_csv(OUT/"锁定预测.csv",dtype={"video_id":str})
    blind=pd.read_csv(OUT/"盲样.tsv",sep="\t",names=["id","caption"],quoting=3,keep_default_na=False)
    if (len(s)!=N or not s.id.equals(blind.id) or not s.video_id.is_unique
            or not np.array_equal(s.id,np.arange(1,N+1))):
        raise ValueError("ID mismatch")
    s["grade"]=g.parse((OUT/"盲读.txt").read_text(),N)
    if s.grade.isna().any():
        raise ValueError("Missing code")
    s["y"]=(s.grade>0).astype(int)
    fields=["id","video_id","row","account","month","grade","y",*PREVIOUS,method,method+"_score"]
    s=s[fields].copy()
    s["caption"]=blind.caption.str.replace(r"^(\s*[=+@-])",r"'\1",regex=True)
    s["error"]=np.select([(s.y==1)&(s[method]==0),(s.y==0)&(s[method]==1)],["漏报","误报"],default="一致")
    save(s,"独立抽样核查")
    save(s[s.error!="一致"],"核查分歧")
    stats=pd.DataFrame([dict(method=name,**metric(s,s[name])) for name in [*PREVIOUS,method]])
    save(stats,"单轮验证")
    ci=intervals(s,method)
    save(ci,"配对区间")
    breakdown=s.groupby("grade")[[*PREVIOUS,method]].sum()
    breakdown.insert(0,"n",s.groupby("grade").size())
    save(breakdown.reset_index(),"分级检出")
    print(stats.to_string(index=False),ci,breakdown,sep="\n")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("step",choices=["develop","audit"])
    cmd=parser.parse_args().step
    if cmd=="develop":
        develop(*read_data())
    if cmd=="audit":
        audit()


if __name__=="__main__":
    main()
