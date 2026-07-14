from __future__ import annotations

from pathlib import Path
import argparse,json


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,required=True);parser.add_argument("--prefix",required=True);parser.add_argument("--output",type=Path,required=True);args=parser.parse_args();candidates=[]
    for model_dir in sorted(args.root.glob(f"{args.prefix}*")):
        normal=model_dir/"eval_normal"/"evaluation_summary.json";corner=model_dir/"eval_corner"/"evaluation_summary.json"
        if normal.exists() and corner.exists():
            n=json.loads(normal.read_text());c=json.loads(corner.read_text());candidates.append({"model_dir":str(model_dir),"normal_success":n["success_rate_percent"],"corner_success":c["success_rate_percent"],"spacing_within_tolerance_rate_percent":min(n.get("spacing_within_tolerance_rate_percent",0.0),c.get("spacing_within_tolerance_rate_percent",0.0)),"spacing_error_mean_m":max(n.get("spacing_error_mean_m",float("inf")),c.get("spacing_error_mean_m",float("inf"))),"score":min(n["success_rate_percent"],c["success_rate_percent"])})
    if not candidates: raise RuntimeError("No evaluated candidates")
    best=max(candidates,key=lambda item:(item["score"],item["normal_success"]+item["corner_success"],item["spacing_within_tolerance_rate_percent"],-item["spacing_error_mean_m"]));result={"best":best,"candidates":candidates,"target_met":best["normal_success"]>=90 and best["corner_success"]>=90};args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2),encoding="utf-8");print(best["model_dir"])
if __name__=="__main__":main()
