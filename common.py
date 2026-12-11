import gzip,json,os,re,time
from datetime import datetime,timezone
from pathlib import Path
from urllib.parse import urlparse,urlunparse
from urllib.robotparser import RobotFileParser
import requests
USER_AGENT=os.getenv("RW_WEB_USER_AGENT","AIMS-BDA-2026-A2-rwandan-web/2.0 (contact: replace-with-real-email)")
SESSION=requests.Session(); SESSION.headers["User-Agent"]=USER_AGENT
_ROBOTS={}; _LAST={}
def domain(x):
 x=str(x or "").strip().lower(); x=re.sub(r"^https?://","",x); x=x.split("/")[0].split(":")[0].strip(".")
 return x.removeprefix("www.")
def url(x):
 x=str(x or "").strip()
 if not x:return None
 if not x.startswith(("http://","https://")):x="https://"+x
 p=urlparse(x)
 return urlunparse((p.scheme.lower(),p.netloc.lower(),p.path or "/","","", "")) if p.hostname else None
def zone(d):
 d=domain(d)
 if d=="gov.rw" or d.endswith(".gov.rw"):return "gov.rw"
 if d.endswith(".ac.rw"):return "ac.rw"
 if d.endswith(".co.rw"):return "co.rw"
 if d.endswith(".org.rw"):return "org.rw"
 return "plain .rw" if d.endswith(".rw") else "outside .rw"
def get(url_,pause=1.0,timeout=25):
 p=urlparse(url_); origin=f"{p.scheme}://{p.netloc}"
 if origin not in _ROBOTS:
  rp=RobotFileParser()
  try:
   r=SESSION.get(origin+"/robots.txt",timeout=timeout)
   if r.status_code in (401,403):rp.disallow_all=True
   elif r.status_code>=400:rp.allow_all=True
   else:rp.parse(r.text.splitlines())
  except requests.RequestException:rp.disallow_all=True
  _ROBOTS[origin]=rp
 if not _ROBOTS[origin].can_fetch(USER_AGENT,url_):raise PermissionError("robots.txt disallows "+url_)
 host=p.netloc.lower(); wait=pause-(time.monotonic()-_LAST.get(host,0))
 if wait>0:time.sleep(wait)
 r=SESSION.get(url_,timeout=timeout,allow_redirects=True); _LAST[host]=time.monotonic(); r.raise_for_status()
 return r
def save_raw(url_,d,html,status,ctype,root="data/bronze",inventory_group="in_scope_rw"):
 folder=Path(root)/("domain="+d)/("ingest_date="+datetime.now(timezone.utc).strftime("%Y-%m-%d"))
 folder.mkdir(parents=True,exist_ok=True)
 name=re.sub(r"[^A-Za-z0-9]+","_",url_)[:100] or "page"
 path=folder/(name+".json.gz")
 obj={"url":url_,"domain":d,"html":html,"http_status":status,"content_type":ctype,"inventory_group":inventory_group,"collected_at":datetime.now(timezone.utc).isoformat()}
 with gzip.open(path,"wt",encoding="utf-8") as f:json.dump(obj,f,ensure_ascii=False)
 return str(path)
