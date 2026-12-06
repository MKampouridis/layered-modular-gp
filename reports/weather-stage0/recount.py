import sys, yaml, collections
"""Descriptive recounts behind the 6 December progress entry (Fable counted; re-derived by Claude (Opus)). Run from the repo root: .venv/bin/python reports/weather-stage0/recount.py"""
import sys
import importlib.util
spec=importlib.util.spec_from_file_location("ws","scripts/make_weather_stage0.py"); ws=importlib.util.module_from_spec(spec); spec.loader.exec_module(ws)
import pandas as pd
from scipy.stats import mannwhitneyu
iso=yaml.safe_load((ws.OUT/"stage0_isolation.yaml").read_text()); df,m=ws._collect(iso,"results/stage0_isolation"); assert not m
planned=[ws.task_label(t) for t in ws.isolation_tasks()]
t,w=ws.rule_table(df,"a4",ws.NOREAD,ws.BUDGETS,planned,0.05)
lv=collections.Counter(k.split("_")[1] for k in planned if w[k]>=1); print("A4>noread wins by level", dict(sorted(lv.items())))
rv=t.groupby("task")[f"{ws.NOREAD}_beats"].any(); print("reverse tasks", list(rv[rv].index))
rr=collections.Counter(k.split("_")[2] for k in planned if w[k]>=1); print("A4 wins by R", dict(sorted(rr.items())))
t3,w3=ws.rule_table(df,"a4","trees_ro",ws.BUDGETS,planned,0.05); print("A4 beats trees_ro (0a):", sum(v>=1 for v in w3.values()), "reverse:", int(t3.groupby('task')['trees_ro_beats'].any().sum()))
pub=yaml.safe_load((ws.OUT/"stage0_public.yaml").read_text()); pdf,pm=ws._collect(pub,"results/stage0_public"); assert not pm
base=pd.read_csv("reports/weather-stage0/baselines.csv")
for arm in ("a4",ws.NOREAD,"trees_ro"):
    _,wins,loss,nr,ok=ws.r0b(pdf,base,arm); print(f"R0b-style {arm}: beats A1 {wins}, loses {loss}, above ridge {nr}, pass {ok}")
d=pdf.assign(budget=ws.PUB_BUDGET_LABEL)
t4,w4=ws.rule_table(d,"a4",ws.NOREAD,[ws.PUB_BUDGET_LABEL],ws.SETS,0.05); print("public A4 beats noread:",sum(v>=1 for v in w4.values()),"reverse:",list(t4[t4[f"{ws.NOREAD}_beats"]].task))
lg=base[base.model=="lightgbm"]
for arm in ("a4",ws.NOREAD):
    b=l=0
    for s in ws.SETS:
        x=pdf[(pdf.arm==arm)&(pdf.task==s)].err.values; y=lg[lg.dataset==s].test_mse.values
        if mannwhitneyu(x,y,alternative="less").pvalue<0.05 and pd.Series(x).median()<pd.Series(y).median(): b+=1
        elif mannwhitneyu(y,x,alternative="less").pvalue<0.05 and pd.Series(y).median()<pd.Series(x).median(): l+=1
    print(f"{arm} vs LightGBM (test MSE): beats {b}, loses {l}, neither {12-b-l}")
med=pdf.groupby(["arm","task"]).r2.median().unstack(0); lgm=lg.groupby("dataset").test_r2.median()
print("A4 median R2 above LightGBM on", int((med["a4"]>lgm.reindex(med.index)).sum()), "of 12")
print("noread >= A4 median R2 on", int((med[ws.NOREAD]>=med["a4"]).sum()), "of 12")
