import argparse
from collections import deque
from pathlib import Path
from urllib.parse import urljoin,urlparse
import pandas as pd
from bs4 import BeautifulSoup
from common import domain,url,get,save_raw
def crawl_one(row,max_pages=5,pause=1.0,bronze="data/bronze"):
 d=domain(row["Domain"]);q=deque([url(row.get("Seed_URL") or d)]);seen=set();logs=[]
 while q and len(seen)<max_pages:
  u=q.popleft()
  if not u or u in seen:continue
  seen.add(u)
  try:
   r=get(u,pause);ctype=r.headers.get("Content-Type","")
   if "text/html" not in ctype.lower():
    logs.append({"url":u,"domain":d,"status":"non_html","bronze_path":""});continue
   html=r.content.decode(r.encoding or "utf-8",errors="replace")
   path=save_raw(r.url,d,html,r.status_code,ctype,bronze,row.get("Inventory_Group","in_scope_rw"))
   logs.append({"url":r.url,"domain":d,"status":"saved","bronze_path":path})
   soup=BeautifulSoup(html,"html.parser")
   for a in soup.find_all("a",href=True):
    v=url(urljoin(r.url,a["href"]));host=domain(urlparse(v).hostname) if v else ""
    if v and (host==d or host.endswith("."+d)) and urlparse(v).path.lower().split(".")[-1] not in {"pdf","jpg","png","zip","doc","docx","xlsx"} and v not in seen:q.append(v)
  except Exception as e:logs.append({"url":u,"domain":d,"status":"error","error":str(e)[:250],"bronze_path":""})
 return logs
def main():
 p=argparse.ArgumentParser();p.add_argument("--registry",default="data/bronze/excel_domain_inventory.csv");p.add_argument("--max-pages-per-domain",type=int,default=2);p.add_argument("--pause",type=float,default=1);p.add_argument("--include-outside",action="store_true");p.add_argument("--bronze",default="data/bronze");p.add_argument("--log",default="data/bronze/crawl_log.csv");a=p.parse_args()
 df=pd.read_csv(a.registry)
 if not a.include_outside:df=df[df.Inventory_Group=="in_scope_rw"]
 logs=[]
 for i,row in enumerate(df.to_dict("records"),1):
  print(f"{i}/{len(df)} {row['Domain']}");logs+=crawl_one(row,a.max_pages_per_domain,a.pause,a.bronze)
 Path(a.log).parent.mkdir(parents=True,exist_ok=True);pd.DataFrame(logs).to_csv(a.log,index=False)
 print(pd.Series([x["status"] for x in logs]).value_counts())
if __name__=="__main__":main()
