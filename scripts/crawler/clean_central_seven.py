"""Rebuild offline from the archived seven accounts. No network access."""
import argparse
import csv
import hashlib
import json
import re
import sqlite3
import sys
import unicodedata
from calendar import monthrange
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

BASE = Path(__file__).resolve().parents[1]
ROOT = BASE.parent
SRC = ROOT/'抖音媒体队列_网页分月版'
RUN = SRC/'三路分月实测_03续采'
RM = ROOT/'人民日报_后台续采_20261226'
sys.path.insert(0, str(SRC))
from month_report import MONTH, published, readonly
from collect import CST, spreadsheet_row

NAMES = ('人民日报','新华社','央视新闻','光明日报','经济日报','中国青年报','中国新闻网')
METRICS = ('likes','comments','favorites','shares','forwards','plays')
INVISIBLE = dict.fromkeys(map(ord, '\u200b\ufeff\u2060\u00ad'))
# A starting hashtag alone does not decide the classification. Require full coverage.
TAGS = re.compile(r"[#＃]\w+(?:(?:[#＃]? +|[#＃])[#＃]\w+)*[#＃]?")
COUNT = re.compile(r'([0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(\.[0-9]+)?([万亿]?)(\+?)')
def check(ok, context):
    if not ok:
        raise ValueError(str(context))

def clean_text(text):
    return ' '.join(unicodedata.normalize('NFC', text.translate(INVISIBLE)).split())

def title_flags(text):
    value = clean_text(text)
    if not value:
        return 'missing'
    if value.endswith(('…', '...')):
        return 'possible_truncation'
    if not any(c.isalnum() for c in value):
        return 'no_words'
    if TAGS.fullmatch(value):
        return 'topic_only_guess'
    return 'ok'

def interpret(raw):
    if not raw:
        return None,'missing'
    match = COUNT.fullmatch(raw)
    if not match:
        return None,'unparsed'
    whole,decimal,unit,plus = match.groups()
    x = Decimal(whole.replace(',','') + (decimal or '')) * {'万':10000,'亿':100000000,'':1}[unit]
    if int(x) != x or x > 2**63-1:
        return None,'unparsed'
    return int(x), 'lower_bound' if plus else 'scaled' if unit else 'integer'

def months(page, group, proxy):
    if page:
        return page[:7], 'page'
    if group:
        return group,'group'
    return proxy,'id_proxy'

def select_pair(rows):
    # Take one intact snapshot, never create a count/time pair from different reads.
    def key(r):
        return (r['tier']!='partial', bool(r['title']), bool(r['profile_count_raw']),
                r['retrieved_at'], r['tier']=='monthly', r['path'])
    return max(rows, key=key)

def safe_csv(row):
    escaped = []
    values = []
    for k,v in row.items():
        if isinstance(v,str) and v.lstrip().startswith(('=', '+', '-', '@')):
            escaped.append(k)
            v = "'" + v
        values.append(v)
    return values + ['|'.join(escaped)]

def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def sources(no, name):
    stem = f'{no}_{name}'
    if no == 32:
        source = RM/'最终版/人民日报_最终进度.sqlite'
        folders = []
    else:
        path = SRC/'原库快照_20261226_1555' if no in (34,37) else RUN/'新账号来源'
        source = path/(stem+'.sqlite')
        folders = sorted(d/stem for d in SRC.glob('三路分月实测_*'))
        if no == 34:
            folders.append(SRC/'实测_央视新闻_独立月度')
    with readonly(source) as db:
        if no == 32:
            (profile,), = db.execute('SELECT profile FROM source')
            identity = (profile, name, 'rmrbxmt')
        else:
            identity, = db.execute('SELECT profile,name,handle FROM source')
    check(name==identity[1] and all(identity), source)
    yield source, 'base', identity
    for d in folders:
        for c in d.glob('*.csv'):
            if MONTH.fullmatch(c.stem):
                check(c.with_suffix('.sqlite').is_file(), c)
        for p in sorted(d.glob('*.sqlite')):
            if MONTH.fullmatch(p.stem):
                yield p, 'monthly' if p.with_suffix('.csv').is_file() else 'partial', identity

def get_rows(p,tier,ident):
    with readonly(p) as db:
        check(db.execute('PRAGMA quick_check').fetchall()==[('ok',)], p)
        if tier!='base':
            check(db.execute('SELECT profile,name,handle,month FROM source').fetchall()==[(*ident,p.stem)], p)
        if tier=='monthly':
            return published(p,ident)[0]
        rows={v:json.loads(raw) for v,raw in db.execute("SELECT id,payload FROM cards WHERE kind='video'")}
    if tier=='base' and ident[1]=='人民日报':
        with (RM/'最终版/人民日报_视频13467条.csv').open(encoding='utf-8-sig',newline='') as f:
            remaining=set(rows)
            for r in csv.DictReader(f):
                v=r['video_id']
                check(v in remaining and r==spreadsheet_row(rows[v]),(p,v))
                remaining.remove(v)
            check(not remaining,p)
    return rows

def read_dates():
    with (RM/'时间核验/02_已知时间对照.csv').open(encoding='utf-8-sig', newline='') as f:
        rows=[r for r in csv.DictReader(f) if r['in_final']=='1']
    verified={}
    for r in rows:
        key=(r['video_id'],r['video_url'])
        check(key not in verified,key)
        value=r['page_published_minute_bjt']
        datetime.strptime(value,'%Y-%m-%d %H:%M')
        verified[key]=value
    return verified

# Columns common to audited data and the separate provisional table.
SCHEMA = """(
 account TEXT, video_id TEXT, title_clean TEXT, title_raw TEXT, video_url TEXT,
 analysis_month TEXT, month_source TEXT, group_month TEXT, id_proxy_month TEXT,
 page_published_minute_bjt TEXT, month_disagrees INTEGER, proxy_boundary INTEGER,
 title_flag TEXT, title_length INTEGER, title_changed INTEGER, title_status TEXT,
 profile_count_raw TEXT, display_value INTEGER, display_type TEXT,
 retrieved_at TEXT, likes TEXT, comments TEXT, favorites TEXT, shares TEXT,
 forwards TEXT, plays TEXT, published_at TEXT, published_text TEXT,
 handle TEXT, source_url TEXT, source_kind TEXT, source_path TEXT,
 month_path TEXT, observations INTEGER, count_varies INTEGER, title_varies INTEGER,
 PRIMARY KEY(account,video_id))"""

def setup(db):
    db.executescript(f"""
    PRAGMA temp_store=MEMORY;
    CREATE TABLE posts {SCHEMA};
    CREATE TABLE pending {SCHEMA};
    CREATE TABLE inventory (path TEXT PRIMARY KEY, account TEXT, tier TEXT, group_month TEXT,
        n_video INTEGER, sqlite_sha256 TEXT, csv_sha256 TEXT);
    CREATE TABLE repeated_reads (account TEXT,video_id TEXT,path TEXT,tier TEXT,title_raw TEXT,
        profile_count_raw TEXT,retrieved_at TEXT,chosen INTEGER);
    CREATE TABLE coverage (account TEXT,calendar_month TEXT,source_status TEXT,PRIMARY KEY(account,calendar_month));
    """)

def store_account(db,no,name,dates,offered,unresolved):
    observations=defaultdict(list)
    verified=set()
    provisional=set()
    for path,tier,ident in sources(no,name):
        rows=get_rows(path,tier,ident)
        ref=str(path.relative_to(ROOT))
        group='' if tier=='base' else path.stem
        if tier=='monthly':
            check(rows,ref)
            verified.add(group)
        elif tier=='partial':
            provisional.add(group)
        db.execute('INSERT INTO inventory VALUES(?,?,?,?,?,?,?)',
                   (ref,name,tier,group,len(rows),digest(path),
                    digest(path.with_suffix('.csv')) if tier=='monthly' else ''))
        for vid,r in rows.items():
            check(re.fullmatch('[0-9]{19}',vid) and r['video_id']==vid and r['account']==name and
                  r['video_url']=='https://www.douyin.com/video/'+vid and r['source_url']==ident[0]
                  and r.get('group_month','')==group,(ref,vid))
            check(datetime.fromisoformat(r['retrieved_at']).utcoffset()==CST.utcoffset(None),(ref,vid))
            check(not r['published_at'] and not r['published_text'], '需审核新出现的逐条发布时间字段')
            r.update(path=ref,tier=tier)
            observations[vid].append(r)

    if name!='人民日报':
        scope={m for m in offered[name] if no!=37 or m<='2025-11'}
        check(scope-verified==unresolved[name] and verified<=scope and
              provisional-verified==unresolved[name],(name,scope-verified,unresolved[name]))
    sql='INSERT INTO {} VALUES('+','.join('?' for _ in db.execute('PRAGMA table_info(posts)'))+')'
    for vid,rows in observations.items():
        r=select_pair(rows)
        base=[x for x in rows if x['tier']!='partial']
        use=base or rows
        table='posts' if base else 'pending'
        if len(rows)>1:
            db.executemany('INSERT INTO repeated_reads VALUES(?,?,?,?,?,?,?,?)',
                [(name,vid,x['path'],x['tier'],x['title'],x['profile_count_raw'],x['retrieved_at'],int(x is r)) for x in rows])
        monthly=[x for x in use if x['tier'] in ('monthly','partial')]
        groups={x['group_month'] for x in monthly}
        check(len(groups)<=1,(name,vid,'conflicting months'))
        group=next(iter(groups),'')
        group_ref=monthly[0]['path'] if monthly else ''
        proxy=datetime.fromtimestamp(int(vid)>>32,CST)
        proxy_month=proxy.strftime('%Y-%m')
        check(2016<=proxy.year and proxy_month<=r['retrieved_at'][:7],(name,vid,proxy_month))
        if r.get('id_year'):
            check(proxy_month==r['id_year']+'-'+r['id_month'],(vid,'id month'))
        page=dates.pop((vid,r['video_url']),'') if no==32 else ''
        ym,basis=months(page,group,proxy_month)
        boundary=int(basis=='id_proxy' and proxy.day in (1,monthrange(proxy.year,proxy.month)[1]))
        title=clean_text(r['title'])
        raw=r['profile_count_raw']
        number,kind=interpret(raw)
        count_varies=len({x['profile_count_raw'] for x in use if x['profile_count_raw']})>1
        title_varies=len({clean_text(x['title']) for x in use if x['title']})>1
        values=(name,vid,title,r['title'],r['video_url'],ym,basis,group,proxy_month,page,
                None if basis=='id_proxy' else int(ym!=proxy_month),boundary,
                title_flags(title),len(title),int(title!=r['title']),r['title_status'],
                raw,number,kind,r['retrieved_at'],*(r[k] for k in METRICS),
                r['published_at'],r['published_text'],ident[2],r['source_url'],r['tier'],
                r['path'],group_ref,len(use),int(count_varies),int(title_varies))
        db.execute(sql.format(table),values)
    observed={m for m, in db.execute('SELECT DISTINCT analysis_month FROM posts WHERE account=?',(name,))}
    for m in sorted(observed|offered.get(name,set())|unresolved.get(name,set())):
        if m in verified:
            status='monthly_checked'
        elif m in unresolved.get(name,set()):
            status='missing_group' if (name,m)==('经济日报','2018-10') else 'end_unconfirmed'
        elif m in observed:
            status='base_only'
        else:
            status='no_evidence'
        db.execute('INSERT INTO coverage VALUES(?,?,?)',(name,m,status))
    db.commit()
    print(name,'观察到的账号视频对',len(observations),'已核月',len(verified),flush=True)

def assemble(db):
    db.executescript("""
    CREATE INDEX by_vid ON posts(video_id);
    CREATE INDEX by_month ON posts(account,analysis_month);
    CREATE TABLE membership AS
    SELECT video_id,count(*) AS n_accounts,group_concat(account,'|') AS accounts FROM
        (SELECT video_id,account FROM posts ORDER BY video_id,account)
        GROUP BY video_id;
    CREATE UNIQUE INDEX membership_id ON membership(video_id);
    CREATE TEMP TABLE titles AS
        SELECT title_clean,count(DISTINCT video_id) AS n FROM posts WHERE title_clean<>'' GROUP BY title_clean;
    CREATE INDEX titles_value ON titles(title_clean);
    CREATE TABLE media AS SELECT p.*, m.accounts,m.n_accounts,
        (m.n_accounts>1) AS multi_account,coalesce(t.n,0) AS title_video_count,
        CASE WHEN p.title_flag!='ok' THEN p.title_flag
             WHEN m.n_accounts>1 THEN 'multi_account'
             WHEN p.title_varies=1 THEN 'title_varies'
             ELSE 'keep' END AS sample_status,
        (p.analysis_month BETWEEN '2019-01' AND '2025-12') AS in_2019_2025
        FROM posts p JOIN membership m USING(video_id) LEFT JOIN titles t ON t.title_clean=p.title_clean;
    CREATE UNIQUE INDEX media_pk ON media(account,video_id);
    CREATE INDEX media_vid ON media(video_id);
    CREATE INDEX media_month ON media(account,analysis_month);
    CREATE VIEW videos AS
        SELECT video_id,accounts,n_accounts,multi_account,video_url,title_clean,title_raw,title_flag,
            analysis_month,month_source,group_month,id_proxy_month,page_published_minute_bjt,
            month_disagrees,proxy_boundary,title_video_count,in_2019_2025,
            CASE WHEN multi_account=0 THEN profile_count_raw END AS profile_count_raw,
            CASE WHEN multi_account=0 THEN display_value END AS display_value,
            CASE WHEN multi_account=0 THEN display_type END AS display_type,
            CASE WHEN multi_account=0 THEN retrieved_at END AS retrieved_at
        FROM media WHERE multi_account=0 OR account=substr(accounts,1,instr(accounts,'|')-1);
    CREATE VIEW analysis AS
        SELECT account,video_id,title_clean,title_raw,video_url,analysis_month,month_source,
            group_month,id_proxy_month,page_published_minute_bjt,month_disagrees,proxy_boundary,
            in_2019_2025,title_length,title_video_count,profile_count_raw,display_value,display_type,
            retrieved_at FROM media WHERE sample_status='keep';
    DROP TABLE posts;
    """)
    check(db.execute("""SELECT count(*) FROM (
         SELECT video_id FROM media WHERE multi_account=1 GROUP BY video_id HAVING
           count(DISTINCT title_raw)>1 OR count(DISTINCT analysis_month)>1 OR
           count(DISTINCT month_source)>1 OR count(DISTINCT title_flag)>1)""").fetchone()[0]==0,
           '跨号文案或年月不一致，需另行裁决')
    check(db.execute('SELECT count(*) FROM pending JOIN membership USING(video_id)').fetchone()[0]==0,
          '待核与主表重叠')
    check(db.execute('PRAGMA integrity_check').fetchall()==[('ok',)],'clean database')
    db.commit()

def ingest(out):
    path=out/'data/clean/central.sqlite'
    check(not path.exists(), '请使用新的输出目录，已有数据库不覆盖')
    path.parent.mkdir(parents=True,exist_ok=True)
    log=SRC/'中央优先三窗_1946.jsonl'
    events=[json.loads(x) for x in log.read_text().splitlines() if x.startswith('{') and x.endswith('}')]
    offered={r['account']:set(r['offered']) for r in events if 'offered' in r}
    unresolved={r['processed_candidates']:set(r['unresolved']) for r in events if 'processed_candidates' in r and 'unresolved' in r}
    dates=read_dates()
    db=sqlite3.connect(path)
    try:
        setup(db)
        for no,name in enumerate(NAMES,32):
            store_account(db,no,name,dates,offered,unresolved)
        check(not dates,'页面日期未匹配')
        assemble(db)
    finally:
        db.close()

M_COLS="""count(*) AS n_pairs, sum(sample_status='keep') AS n_text,
sum(title_flag='missing') AS missing_title, sum(title_flag='possible_truncation') AS may_cut,
sum(title_flag='topic_only_guess') AS topic_guess, sum(multi_account) AS cross_account,
sum(month_source='group') AS grouped_month, sum(month_source='id_proxy') AS proxy_month,
sum(month_source='page') AS page_dates, sum(coalesce(month_disagrees,0)) AS month_diff,
sum(display_type='missing') AS missing_badge, sum(in_2019_2025 AND sample_status='keep') AS text_2019_2025"""
EXPORTS={
'data/clean/01_媒体视频主表.csv':'SELECT * FROM media ORDER BY account,analysis_month,video_id',
'data/clean/02_全局视频去重.csv':'SELECT * FROM videos ORDER BY video_id',
'data/analysis/03_建议文本样本.csv':'SELECT * FROM analysis ORDER BY account,analysis_month,video_id',
'data/analysis/04_话题补充.csv':'SELECT * FROM topic_addback ORDER BY account,analysis_month,video_id',
'data/clean/05_仅暂存待核.csv':'SELECT * FROM pending ORDER BY account,analysis_month,video_id',
'tables/媒体汇总.csv':f'SELECT account,{M_COLS} FROM media GROUP BY account ORDER BY account',
'tables/分年汇总.csv':f"""SELECT account,substr(analysis_month,1,4) AS year,
count(distinct analysis_month) AS months_with_rows,{M_COLS}
FROM media GROUP BY account,year ORDER BY account,year""",
'tables/分月覆盖.csv':"""WITH m AS (SELECT account,analysis_month,count(*) AS n_pairs,
 sum(sample_status='keep') AS n_text, sum(month_source='id_proxy') AS proxy_month,
 sum(coalesce(month_disagrees,0)) AS month_diff FROM media GROUP BY account,analysis_month),
 u AS (SELECT account,group_month,count(*) AS n_pending FROM pending GROUP BY account,group_month)
 SELECT c.account,c.calendar_month,c.source_status,m.n_pairs,m.n_text,m.proxy_month,m.month_diff,u.n_pending
 FROM coverage c LEFT JOIN m ON m.account=c.account AND m.analysis_month=c.calendar_month
 LEFT JOIN u ON u.account=c.account AND u.group_month=c.calendar_month ORDER BY 1,2""",
'tables/跨号记录.csv':"""SELECT video_id,account,accounts,analysis_month,video_url,title_clean,
profile_count_raw,retrieved_at,source_path FROM media WHERE multi_account=1 ORDER BY video_id,account""",
'tables/月份分歧.csv':"""SELECT account,video_id,video_url,analysis_month,month_source,group_month,
id_proxy_month,substr(analysis_month,1,4)<>substr(id_proxy_month,1,4) AS year_diff,
month_path FROM media WHERE month_disagrees=1 ORDER BY account,analysis_month,video_id""",
'tables/标题与归属复查.csv':"""SELECT account,video_id,video_url,title_raw,title_clean,sample_status,
analysis_month FROM media WHERE sample_status<>'keep' ORDER BY sample_status,account,video_id""",
'tables/来源清单.csv':'SELECT * FROM inventory ORDER BY path',
}
def write_csv(path,cur):
    path.parent.mkdir(parents=True,exist_ok=True)
    cols=[col[0] for col in cur.description]
    n=0
    with path.open('x',encoding='utf-8-sig',newline='') as out:
        writer=csv.writer(out)
        writer.writerow(cols+['escaped_fields'])
        for r in cur:
            writer.writerow(safe_csv(dict(zip(cols,r,strict=True))))
            n+=1
    return n

def prepare_views(db):
    # Keep the two samples disjoint and compatible for a sensitivity check.
    cols=','.join(r[1] for r in db.execute('PRAGMA table_info(analysis)'))
    db.execute(f"""CREATE VIEW topic_addback AS SELECT {cols} FROM media
        WHERE sample_status='topic_only_guess' AND multi_account=0 AND title_varies=0""")
    db.execute('CREATE VIEW text_with_topics AS SELECT * FROM analysis UNION ALL SELECT * FROM topic_addback')
    db.execute('CREATE TABLE provenance (path TEXT PRIMARY KEY,sha256 TEXT)')
    paths=[RM/'时间核验/02_已知时间对照.csv',RM/'最终版/人民日报_视频13467条.csv',
           SRC/'中央优先三窗_1946.jsonl',SRC/'month_report.py',SRC/'collect.py',SRC/'month_store.py']
    db.executemany('INSERT INTO provenance VALUES(?,?)',[(str(p.relative_to(ROOT)),digest(p)) for p in paths])
    db.commit()

def export(out):
    path=out/'data/clean/central.sqlite'
    check(path.is_file(),path)
    db=sqlite3.connect(path)
    try:
        db.execute('PRAGMA temp_store=MEMORY')
        prepare_views(db)
        db.execute('VACUUM')
        db.execute('PRAGMA query_only=ON')
        counts={}
        for filename,sql in EXPORTS.items():
            counts[filename]=write_csv(out/filename,db.execute(sql))
            print(filename,counts[filename],flush=True)
        with (out/'tables/导出行数.json').open('x',encoding='utf-8') as f:
            json.dump(counts,f,ensure_ascii=False,indent=2)
    finally:
        db.close()

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('out',type=Path,help='new version directory, never an existing path')
    out=parser.parse_args().out.resolve()
    check(out.parent==ROOT and not out.exists(),'必须使用采集项目内的新同级目录')
    ingest(out)
    export(out)
