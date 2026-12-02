import os,re,html,collections
from html.parser import HTMLParser
import sys; root=sys.argv[1] if len(sys.argv)>1 else '/tmp/dlsite'
pages={}
class P(HTMLParser):
    def __init__(s): super().__init__(); s.ids=set(); s.links=[]
    def handle_starttag(s,t,a):
        a=dict(a)
        if 'id' in a: s.ids.add(a['id'])
        if t=='a' and a.get('name'): s.ids.add(a['name'])
        for k in ('href','src'):
            if a.get(k): s.links.append((t,k,a[k]))
for dp,dn,fn in os.walk(root):
    for f in fn:
        if f.endswith('.html'):
            p=os.path.join(dp,f); x=P(); x.feed(open(p,encoding='utf-8').read())
            url='/deep-learning'+p[len(root):].replace('index.html','')
            pages[url]=x
bad=collections.defaultdict(list)
for url,x in pages.items():
    for t,k,l in x.links:
        if l.startswith(('http','mailto','javascript','data:')) or l.startswith('{{'): continue
        if l.startswith('#'):
            if html.unescape(l[1:]) and html.unescape(l[1:]) not in x.ids and l!='#': bad[url].append('anchor '+l)
            continue
        path,_,frag=l.partition("#"); path=__import__("urllib.parse").parse.unquote(path.split("?")[0])
        if not path.startswith('/'): 
            path=os.path.normpath(os.path.join(url,path))+('/' if path.endswith('/') else '')
        if not path.startswith('/deep-learning'):
            if path in ('/',) or path.startswith('/assets/img'): continue
            bad[url].append('outside '+l); continue
        target=path if path.endswith('/') else path
        fs=root+path[len('/deep-learning'):]
        if path.endswith('/'):
            if path not in pages: bad[url].append('missing page '+l); continue
            if frag and not frag.startswith('tag=') and html.unescape(frag) not in pages[path].ids: bad[url].append('missing anchor '+l)
        elif not os.path.exists(fs): bad[url].append('missing file '+l)
for u,v in sorted(bad.items()):
    print(u,len(v)); [print('   ',i) for i in v[:12]]
print('pages',len(pages))
