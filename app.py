import csv, json, re, os, time, webbrowser, threading, traceback, io
from pathlib import Path
from urllib.request import Request, urlopen
from urllib.parse import urlencode,urljoin,urlparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import Counter,defaultdict
from datetime import datetime
import numpy as np
import pymupdf as pdf
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
D=ROOT/'data'
D.mkdir(exist_ok=True)
C=dict(zip('600398 603877 603518 603587 603808 603839 603908 605138 603116 603365 603958 600400'.split(),
'海澜之家 太平鸟 锦泓集团 地素时尚 歌力思 安正时尚 牧高笛 盛泰集团 红蜻蜓 水星家纺 哈森股份 红豆股份'.split()))
Q=['海澜之家营业收入是多少？','太平鸟归属于上市公司股东的净利润是多少？','地素时尚主要品牌有哪些？','歌力思线上销售渠道有哪些？','红豆股份的主要业务是什么？','红蜻蜓存货账面价值是多少？','水星家纺研发投入金额是多少？','牧高笛主要风险有哪些？','全部公司分别披露了哪些主要风险？','全部公司分别采用哪些销售渠道和经营模式？']
SITE='https://www.sse.com.cn/disclosure/listedinfo/regular/'
def save(p,x):
 t=p.with_suffix('.tmp')
 t.write_text(json.dumps(x,ensure_ascii=False),encoding='utf8')
 t.replace(p)
def read(p,fallback):
 return json.loads(p.read_text(encoding='utf8')) if p.exists() else fallback
def get(url):
 with urlopen(Request(url,headers={'Referer':SITE,'User-Agent':'Mozilla/5.0'}),timeout=25) as r:
  return r.read()
def check(doc,c):
 front=re.sub(r'\s','', ''.join(p.get_text() for p in listpages(doc,3)))
 if len(doc)<40 or c not in front or '2025年年度报告' not in front.replace("2025年度报告","2025年年度报告") or '年度报告摘要' in front:
  raise ValueError('请检查封面代码、年度、全文及可复制文字')
def listpages(doc,n):
 for i in range(min(n,len(doc))):yield doc[i]
def download(c):
 args={'jsonCallBack':'jsonpCallback12345','isPagination':'true','pageHelp.pageSize':50,'pageHelp.pageNo':1,'pageHelp.beginPage':1,'pageHelp.cacheSize':1,'pageHelp.endPage':1,'productId':c,'securityType':'0101,120100,020100,020200,120200','reportType2':'DQBG','reportType':'YEARLY','beginDate':'2026-01-01','endDate':'2026-12-27'}
 raw=get('https://query.sse.com.cn/security/stock/queryCompanyBulletin.do?'+urlencode(args)).decode()
 j=json.loads(raw[raw.index('{'):raw.rindex('}')+1])
 for x in (j.get('pageHelp') or {}).get('data') or j.get('result') or []:
  title=re.sub(r'\s','',str(x.get('TITLE') or x.get('title')))
  if '2025年年度报告' not in title.replace("2025年度报告","2025年年度报告") or re.search('摘要|关于|英文|提示|公告|意见|说明',title):continue
  url=urljoin(SITE.split('/disclosure')[0]+'/',x.get('URL') or x.get('url') or '').replace('http://','https://')
  if not (urlparse(url).hostname or '').endswith('.sse.com.cn') or not url.lower().endswith('.pdf'):continue
  b=get(url)
  with pdf.open(stream=b,filetype='pdf') as doc:check(doc,c)
  (D/(c+'.pdf')).write_bytes(b)
  return url
 raise ValueError('未匹配到年报全文，请手动导入')
def extract(c,p):
 rows=[];sec='封面与提示';warn=0
 with pdf.open(p) as doc:
  check(doc,c)
  for pg in doc:
   n=pg.number+1
   if n%10==1:state['msg']=f'{C[c]} · 正在解析第 {n} / {len(doc)} 页'
   raw=pg.get_text(sort=True)
   head=re.search(r'(?m)^\s*(第[一二三四五六七八九十百0-9]+节[ \t　]*[^\n]{2,26})\s*$',raw)
   if head and '...' not in head[1]:sec=head[1].strip()
   def add(kind,text):
    if text.strip():rows.append(dict(code=c,page=n,section=sec,kind=kind,text=text.strip(),id=f'{c}-P{n}-{len(rows)+1}'))
   text=re.sub(r'[ \t]+',' ',raw)
   for i in range(0,len(text),465):
    part=text[i:i+540]
    if len(part.strip())>16:add('正文',part)
   try:
    for t in pg.find_tables().tables:
     grid=[[' '.join((v or '').split()) for v in line] for line in t.extract()]
     if len(grid)<2:continue
     header=' | '.join(grid[0])
     for k in range(1,len(grid),6):
      add('表格',header+'\n'+'\n'.join(' | '.join(line) for line in grid[k:k+6]))
   except Exception:warn+=1
 if not rows:raise ValueError('无法提取文本')
 return rows,warn
def tokens(s):
 s=re.sub(r'\s','',s)
 return re.findall(r'(?=([一-鿿]{2}))',s)+re.findall('[a-zA-Z0-9]+',s)
class Index:
 def __init__(self,rows):
  self.rows=rows
  self.post=defaultdict(list);lens=[]
  corpus=[x['text'] for x in rows]
  for i,text in enumerate(corpus):
   w=Counter(tokens(text));lens.append(sum(w.values()))
   for k,v in w.items():self.post[k].append((i,v))
  self.norm=1.5*(.25+.75*np.array(lens)/max(1,np.mean(lens)))
  self.v=TfidfVectorizer(analyzer='char',ngram_range=(2,3),max_features=24000,sublinear_tf=True)
  X=self.v.fit_transform(corpus)
  self.svd=TruncatedSVD(n_components=min(80,min(X.shape)-1),random_state=42,n_iter=4)
  with threadpool_limits(limits=2):self.matrix=normalize(self.svd.fit_transform(X))
 def search(self,q):
  codes=[c for c,name in C.items() if name in q or c in q]
  wide='全部公司' in q
  if wide:codes=list(C)
  key=q
  for c in codes:key=key.replace(C[c],'').replace(c,'')
  key=re.sub('全部公司|分别|披露了|采用|是多少|是什么|有哪些|[？?的]','',key)
  N=len(self.rows);score=np.zeros(N)
  for w in set(tokens(key)):
   z=self.post.get(w,[])
   if z:
    i,f=np.array(z).T
    score[i]+=np.log(1+(N-len(i)+.5)/(len(i)+.5))*f*2.5/(f+self.norm[i])
  vec=self.matrix@normalize(self.svd.transform(self.v.transform([key])))[0]
  hits=[];answers=[]
  for c in codes or ['']:
   pool=np.array([i for i,r in enumerate(self.rows) if not c or r['code']==c],dtype=int)
   if not len(pool) or not key or score[pool].max()<=0:continue
   rank=np.zeros(N)
   for a in [score,vec]:
    idx=pool[np.argsort(-a[pool])[:60]]
    idx=idx[a[idx]>0];rank[idx]+=1/(30+np.arange(len(idx)))
   cand=pool[np.argsort(-rank[pool])]
   cand=[i for i in cand if score[i]>0][:3 if codes else 6]
   if not cand:continue
   best=-1;quote=''
   for i in cand:
    r=self.rows[i]
    hits.append(dict(r,bm=round(float(score[i]),3),cos=round(float(vec[i]),3)))
    lines=r['text'].splitlines()
    for j,line in enumerate(lines):
     value=len(set(tokens(line))&set(tokens(key)))+.3*(r['kind']=='表格')+.1*bool(re.search(r'\d',line))
     if value>best:
      best=value
      quote=f"{C[r['code']]} 〔{r['id']}〕 "+('表头 '+lines[0]+'\n' if r['kind']=='表格' and j else '')+'\n'.join(lines[j:j+2])[:330]
   answers.append(quote)
  return dict(question=q,answer='\n\n'.join(answers) or '未找到匹配证据，请核对公司或关键词。',hits=hits,missing=[C[c] for c in codes if not any(h['code']==c for h in hits)])
state={'busy':False,'msg':'等待导入','issues':{},'count':{},'tables':0}
index=None
def build(auto):
 global index
 rows=[];urls=read(D/'sources.json',{})
 try:
  state.update(issues={},count={},tables=0)
  index=None
  for c in C:
   p=D/(c+'.pdf');cache=D/(c+'.json')
   try:
    if auto and not p.exists():
     state['msg']='查询上交所 · '+C[c];time.sleep(1)
     urls[c]=download(c);save(D/'sources.json',urls)
    if not p.exists():raise ValueError('缺少 '+p.name)
    tag=[p.stat().st_size,p.stat().st_mtime_ns]
    data=read(cache,{})
    if data.get('tag')!=tag:
     blocks,w=extract(c,p)
     data=dict(tag=tag,rows=blocks,warn=w);save(cache,data)
    rows.extend(data['rows']);state['count'][c]=len(data['rows'])
    state['tables']+=sum(r['kind']=='表格' for r in data['rows'])
    if data['warn']:state['issues'][c]=f"{data['warn']} 页表格需人工核对"
   except Exception as e:state['issues'][c]=str(e)[:110]
  if rows:
   state['msg']='正在建立 LSA 向量索引与 BM25 索引'
   index=Index(rows);state['msg']=f'已索引 {len(rows)} 个文本块'
  else:state['msg']='等待财报，请按下方公司代码手动导入'
 except Exception as e:state['msg']=str(e);traceback.print_exc()
 finally:state['busy']=False
E=D/'review.json'
def export():
 records=read(E,{})
 buf=io.StringIO();w=csv.writer(buf)
 w.writerow(['题号','问题','摘录答案','召回块','未覆盖','判断','核对依据与原因'])
 for i,q in enumerate(Q):
  r=records.get(str(i),{})
  w.writerow([i+1,q,r.get('answer',''),' '.join(x['id'] for x in r.get('hits',[])),','.join(r.get('missing',[])),r.get('grade','待测'),"'"+r.get('note','')])
 return buf.getvalue().encode('utf-8-sig')
class Handler(BaseHTTPRequestHandler):
 def out(self,x,mime='application/json'):
  if not isinstance(x,bytes):x=json.dumps(x,ensure_ascii=False).encode()
  self.send_response(200);self.send_header('Content-Type',mime)
  self.send_header('Content-Length',str(len(x)));self.end_headers();self.wfile.write(x)
 def do_GET(self):
  if self.path=='/':return self.out((ROOT/'index.html').read_bytes(),'text/html;charset=utf-8')
  if self.path=='/state':return self.out(dict(**state,companies=C,questions=Q,grades={k:v['grade'] for k,v in read(E,{}).items()},ready=index is not None))
  if self.path=='/review.csv':return self.out(export(),'text/csv;charset=utf-8')
  if re.fullmatch(r'/\d{6}.pdf',self.path) and self.path[1:7] in C and (D/self.path[1:]).exists():return self.out((D/self.path[1:]).read_bytes(),'application/pdf')
  self.send_error(404)
 def do_POST(self):
  if self.headers.get('Origin')!=f'http://127.0.0.1:{self.server.server_port}' or self.headers.get('Content-Type')!='application/json':return self.send_error(403)
  try:
   a=json.loads(self.rfile.read(min(4096,int(self.headers['Content-Length']))))
   if state['busy']:return self.out({'error':'正在建库，请稍候'})
   if self.path=='/build':
    state['busy']=True;threading.Thread(target=build,args=(a['auto'],),daemon=True).start();return self.out({})
   if index is None:return self.out({'error':'请先导入年报'})
   if self.path=='/ask':return self.out(index.search(a['q'][:150]))
   if self.path=='/save':
    i=int(a['i']);r=index.search(Q[i]);r.update(grade=a['grade'],note=a['note'],date=datetime.now().isoformat())
    t=read(E,{});t[str(i)]=r;save(E,t);return self.out({})
   self.send_error(404)
  except Exception as e:self.out({'error':str(e)})
if __name__=='__main__':
 server=ThreadingHTTPServer(('127.0.0.1',0),Handler)
 url=f'http://127.0.0.1:{server.server_port}/'
 print('保持此窗口打开。浏览器地址',url)
 if list(D.glob('*.pdf')):
  state['busy']=True;threading.Thread(target=build,args=(False,),daemon=True).start()
 webbrowser.open(url)
 server.serve_forever()
