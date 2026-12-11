import argparse,pandas as pd
from pathlib import Path
from common import domain,url,zone
def load_inventory(path):
 book=pd.ExcelFile(path)
 rw=pd.read_excel(path,sheet_name=".rw sites",header=3).dropna(subset=["Domain"]).copy()
 rw["Domain"]=rw["Domain"].map(domain); rw["Zone"]=rw["Domain"].map(zone)
 rw["Seed_URL"]=rw["Domain"].map(url); rw["Inventory_Group"]="in_scope_rw"
 frames=[rw]
 if "Outside .rw" in book.sheet_names:
  out=pd.read_excel(path,sheet_name="Outside .rw",header=2).dropna(subset=["Domain"]).copy()
  out["Domain"]=out["Domain"].map(domain); out["Zone"]=out["Domain"].map(zone)
  out["Seed_URL"]=out["Domain"].map(url); out["Inventory_Group"]="outside_rw_context"; frames.append(out)
 return pd.concat(frames,ignore_index=True,sort=False).drop_duplicates("Domain")
def main():
 p=argparse.ArgumentParser();p.add_argument("--excel",required=True,help="Project 1 .rw websites to look for.xlsx");p.add_argument("--output",default="data/bronze/excel_domain_inventory.csv");a=p.parse_args()
 d=load_inventory(a.excel);Path(a.output).parent.mkdir(parents=True,exist_ok=True);d.to_csv(a.output,index=False)
 print("Domains:",len(d));print(d.groupby(["Inventory_Group","Zone"]).size());print("Saved",a.output)
if __name__=="__main__":main()
