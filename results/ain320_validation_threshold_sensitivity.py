"""Supplementary threshold analysis of saved AIN 320 development predictions."""
import csv
import hashlib
import io
import json
import math
from fractions import Fraction
from itertools import groupby
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

WORK=Path("results")
REVIEW=WORK/"AIN320_Comparative_ThreeEpoch_Review.zip"
OUT=WORK/"AIN320_Validation_Threshold_Sensitivity.zip"
HIST=WORK/"m3b-precision-recall-2026-11-11"
NAMES={"historical":"Historical DenseNet-121","A":"A · ResNet-18","B":"B · Mixed DenseNet-121"}
RULES={"precision80":"Recall at ≥80% precision","f1":"Maximum F1",
       "balanced_accuracy":"Maximum balanced accuracy","fixed":"Fixed 0.50"}
CONVENTIONS=(
 "The positive call is TB softmax score ≥ cutoff. Candidate optimized cutoffs are the distinct observed "
 "validation scores. Include tied scores together and exclude empty-positive candidates. "
 "For the existing rule, require precision ≥ 4/5, then maximize recall, minimize false positives, and prefer the highest cutoff. "
 "For maximum F1 and maximum balanced accuracy, maximize the respective objective first, "
 "then prefer higher precision, higher recall, and the higher cutoff. Objectives and ties are compared as exact fractions. "
 "The fixed reference is 0.5. Balance is described by |precision − recall| and by "
 "max(accuracy, precision, recall) − min(accuracy, precision, recall). Smaller spreads mean closer values."
)

def digest(contents):return hashlib.sha256(contents).hexdigest()
def records(contents):return list(csv.DictReader(io.StringIO(contents.decode("utf-8-sig"),newline="")))
def check_close(x,y):assert math.isclose(x,y,rel_tol=1e-14,abs_tol=1e-15),(x,y)
def expected_files(run,epoch):
 if run=="historical" and epoch==1:return HIST/"predictions.csv", HIST/"metrics.json"
 d=WORK/"comparative"/run/"develop" if epoch==1 else WORK/"comparative-extension"/run/"epoch-03"
 return d/"validation.csv",d/"threshold.json"

def statistics(cut,tn,fp,fn,tp):
 prec=Fraction(tp,tp+fp) if tp+fp else None
 recall=Fraction(tp,tp+fn)
 specific=Fraction(tn,tn+fp)
 acc=Fraction(tn+tp,tn+fp+fn+tp)
 return {"threshold":cut,"tn":tn,"fp":fp,"fn":fn,"tp":tp,
  "accuracy":acc,"precision":prec,"recall":recall,"specificity":specific,
  "f1":Fraction(2*tp,2*tp+fp+fn) if 2*tp+fp+fn else Fraction(0),
  "balanced_accuracy":(recall+specific)/2,
  "precision_recall_gap":abs(prec-recall) if prec is not None else None,
  "accuracy_precision_recall_range":max(acc,prec,recall)-min(acc,prec,recall) if prec is not None else None}

# The fixed 0.5 comparison uses exactly that cutoff even when no validation image received that
# score.
def count_at(points,cut):
 tn=fp=fn=tp=0
 for score,y in points:
  decision=score>=cut
  if y:
   tp+=decision;fn+=not decision
  else:
   fp+=decision;tn+=not decision
 return statistics(cut,tn,fp,fn,tp)

def sweep(points):
 positives=sum(y for _,y in points);negatives=len(points)-positives
 tp=fp=0; candidates=[]
 for cut,group in groupby(sorted(points,reverse=True),key=lambda x:x[0]):
  for _,true in group:tp+=true;fp+=not true
  candidates.append(statistics(cut,negatives-fp,fp,positives-tp,tp))
 return candidates

def select(points,candidates):
 # Five times TP must be at least four times all positive calls. This tests the 80% precision
 # target without rounding.
 eligible=[r for r in candidates if 5*r["tp"]>=4*(r["tp"]+r["fp"])]
 return {"precision80":max(eligible,key=lambda r:(r["tp"],-r["fp"],r["threshold"])),
         **{k:max(candidates,key=lambda r:(r[k],r["precision"],r["recall"],r["threshold"])) for k in ("f1","balanced_accuracy")},
         "fixed":count_at(points,.5)}

def numbers(r):
 return {k:float(v) if isinstance(v,Fraction) else v for k,v in r.items()}

def csv_bytes(items):
 f=io.StringIO(newline="")
 w=csv.DictWriter(f,fieldnames=list(items[0]))
 w.writeheader();w.writerows(items)
 return f.getvalue().encode("utf-8")

# All inputs below are validation-only. Never read held-out prediction rows.
split=Path("data/manifests/tbx11k_split.csv")
# Use the frozen validation IDs to catch a missing row or a held-out image in the sweep.
expected=sorted((r["sample_id"],int(r["internal_label"])) for r in records(split.read_bytes()) if r["split"]=="validation")
assert len(expected)==len({x for x,_ in expected})==1239
assert [sum(label==k for _,label in expected) for k in range(3)]==[570,549,120]
review_hash=digest(REVIEW.read_bytes())
assert review_hash=="13cea18eed3efaea4d27738454a9458fac52253493764d086abe317c5bec1e9f"
all_results=[]; all_curves=[]; data={}; anchors={split.as_posix():digest(split.read_bytes())}
with ZipFile(REVIEW) as z:
 for run in NAMES:
  for epoch in (1,3):
   pred_path,threshold_path=expected_files(run,epoch)
   pred=pred_path.read_bytes();th=threshold_path.read_bytes()
   assert pred==z.read(pred_path.as_posix()) and th==z.read(threshold_path.as_posix())
   anchors.update({pred_path.as_posix():digest(pred),threshold_path.as_posix():digest(th)})
   reference=json.loads(th)
   if run=="historical" and epoch==1:reference=reference["targets_percent"]["80"]
   rows=records(pred)
   assert [(r["sample_id"],int(r["true_class"])) for r in rows]==expected
   points=[]
   for r in rows:
    score=float(r["tb_score"])
    logits=[float(r[f"logit_{k}"]) for k in ("healthy","sick_non_tb","tb")]
    assert all(map(math.isfinite,logits)) and 0<=score<=1
    ex=[math.exp(v-max(logits)) for v in logits];check_close(score,ex[2]/sum(ex))
    points.append((score,int(r["true_class"])==2))
   choices=sweep(points); results=select(points,choices)
   base=results["precision80"]
   for k in ("threshold","tp","fp","fn"):assert base[k]==reference[k]
   for k in ("precision","recall"):check_close(float(base[k]),reference[k])
   if "tn" in reference:assert base["tn"]==reference["tn"]
   # Recount each selected operating point directly from score/label rows.
   for name,row in results.items():
    assert row==count_at(points,row["threshold"])
    out={"model":run,"epoch":epoch,"strategy":name,**numbers(row)}
    out["gap_improvement_pp"]=100*float(base["precision_recall_gap"]-row["precision_recall_gap"]) if row["precision"] is not None else None
    out["range_improvement_pp"]=100*float(base["accuracy_precision_recall_range"]-row["accuracy_precision_recall_range"]) if row["precision"] is not None else None
    all_results.append(out)
   lookup={r["threshold"]:r for r in choices}
   for cut in (0.0,.5,1.0):lookup[cut]=count_at(points,cut)
   curve=[lookup[x] for x in sorted(lookup)]
   all_curves.extend({"model":run,"epoch":epoch,**numbers(r)} for r in curve)
   data[run,epoch]=(choices,curve,results)

plt.rcParams.update({"font.family":"DejaVu Sans","axes.spines.top":False,"axes.spines.right":False,
                     "figure.facecolor":"white","font.size":9,"svg.fonttype":"none"})
INK="#162d43"; ACCENT="#206e95"
colors={"accuracy":"#4d5665","precision":"#206e95","recall":"#b44b28","specificity":"#178367","f1":"#754a9d"}
style={"precision80":("#182b3b","o","-"),"f1":("#7a4699","s","--"),
       "balanced_accuracy":("#c65a21","D","-."),"fixed":("#767f8f","^",":")}
metric_labels={"accuracy":"Accuracy","precision":"Precision","recall":"Recall","specificity":"Specificity","f1":"F1"}
def figure(title,caption):
 fig,axes=plt.subplots(3,2,figsize=(11.7,9.8),sharex=True,sharey=True)
 fig.subplots_adjust(left=.091,right=.959,top=.861,bottom=.165,wspace=.19,hspace=.42)
 fig.text(.091,.958,title,fontsize=21,fontweight="bold",color=INK)
 fig.text(.091,.919,caption,fontsize=9.4,color=INK)
 return fig,axes

pr,pr_ax=figure("Precision–recall operating points","TBX11K validation · 1,239 images per panel · 120 TB positives")
tp,tp_ax=figure("Threshold performance on TBX11K validation","Lines show the effect of changing the cutoff. Vertical markers show the four selected operating points.")
tp.subplots_adjust(bottom=.205)
for i,run in enumerate(NAMES):
 for j,e in enumerate((1,3)):
  choices,curve,results=data[run,e]
  x=pr_ax[i,j]; y=tp_ax[i,j]
  for ax in (x,y):
   ax.set_title(f"{NAMES[run]}  /  Epoch {e}",loc="left",fontsize=10.5,fontweight="bold",color=INK)
   ax.set(xlim=(0,1.01),ylim=(0,1.02),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1])
   ax.grid(alpha=.18)
  x.plot([float(r["recall"]) for r in choices],[float(r["precision"]) for r in choices],color=ACCENT,lw=1.65)
  x.axhline(120/1239,ls=":",color="#a0a7b1",linewidth=.8)
  for m,c in colors.items():
   y.step([r["threshold"] for r in curve],[float(r[m]) if r[m] is not None else math.nan for r in curve],where="pre",color=c,lw=1.25)
  for k in reversed(tuple(RULES)):
   r=results[k]; color,marker,linestyle=style[k]
   if r["precision"] is not None:
    size={"precision80":4,"f1":7,"balanced_accuracy":10,"fixed":13}[k]
    x.plot(float(r["recall"]),float(r["precision"]),color=color,marker=marker,ms=size,mfc="none",mew=1.25,linestyle="none")
   y.axvline(r["threshold"],ls=linestyle,color=color,lw=1.15,alpha=.78)
  if j==0:x.set_ylabel("Precision");y.set_ylabel("Metric value")
  if i==2:x.set_xlabel("Recall");y.set_xlabel("TB softmax cutoff")
pr.legend(handles=[Line2D([],[],color=style[k][0],marker=style[k][1],mfc="none",linestyle="none",label=v) for k,v in RULES.items()],
          loc="lower center",bbox_to_anchor=(.525,.076),ncol=4,frameon=False,fontsize=8.5)
pr.text(.091,.038,"Overlapping markers indicate identical precision and recall. The dotted horizontal line shows TB prevalence.",fontsize=8.7,color=INK)
tp.legend(handles=[Line2D([],[],color=c,label=metric_labels[k]) for k,c in colors.items()],
          loc="lower center",bbox_to_anchor=(.525,.106),ncol=5,frameon=False,fontsize=8.5)
tp.legend(handles=[Line2D([],[],color=style[k][0],ls=style[k][2],label=v) for k,v in RULES.items()],
          loc="lower center",bbox_to_anchor=(.525,.062),ncol=4,frameon=False,fontsize=8.5)
tp.text(.091,.028,"Cutoff markers may overlap. Precision is undefined when no image is called TB.",fontsize=8.7,color=INK)

def md(*x):return "| "+" | ".join(map(str,x))+" |"
def pct(x):return "—" if x is None else f"{100*x:.2f}%"
lines=["# AIN 320 supplementary validation threshold analysis","",
 "December 5, 2026. All six panels use the same frozen 1,239 TBX11K validation IDs (120 TB and 1,119 non-TB). "
 "The analysis uses saved logits and scores. The main experimental cutoffs remain in force.","",
 "## Selection rules fixed before the sweep","",CONVENTIONS,"",
 "The existing selection and confusion counts were independently reproduced for all six model–epoch combinations. "
 "Accuracy can favor the majority class here. Balanced accuracy averages sensitivity and specificity. "
 "Each optimized point is estimated on the validation set that selected it, so these comparisons are exploratory.","",
 "## Operating points","",
 "| Model | Epoch | Selection | Cutoff | Accuracy | Precision | Recall | Specificity | F1 | Balanced accuracy | TN / FP / FN / TP | P–R gap (pp) | 3-metric spread (pp) |",
 "| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |"]
for r in all_results:
 lines.append(md(NAMES[r["model"]],r["epoch"],RULES[r["strategy"]],f'{r["threshold"]:.9g}',
                 *(pct(r[k]) for k in ("accuracy","precision","recall","specificity","f1","balanced_accuracy")),
                 " / ".join(str(r[k]) for k in ("tn","fp","fn","tp")),
                 *(f'{100*r[k]:.2f}' if r[k] is not None else "—" for k in ("precision_recall_gap","accuracy_precision_recall_range"))))
lines+=["","## Which rules reduced imbalance?","",
 "| Alternative | Narrower precision–recall gap | Narrower accuracy/precision/recall spread | Both narrower |",
 "| --- | ---: | ---: | ---: |"]
improvements={}
for key in ("f1","balanced_accuracy","fixed"):
 rr=[r for r in all_results if r["strategy"]==key]
 better_gap=[r for r in rr if r["gap_improvement_pp"] is not None and r["gap_improvement_pp"]>0]
 better_range=[r for r in rr if r["range_improvement_pp"] is not None and r["range_improvement_pp"]>0]
 both=[r for r in better_gap if r in better_range]
 improvements[key]={"gap":len(better_gap),"range":len(better_range),"both":len(both)}
 lines.append(md(RULES[key],f"{len(better_gap)}/6",f"{len(better_range)}/6",f"{len(both)}/6"))
lines+=["","Smaller gaps can come from lower recall or a less demanding operating point. Use the associated F1, accuracy and class counts to judge whether a smaller gap is desirable. The spread is a reporting aid and was not used to select a threshold.","",
        "![Precision–recall curves](precision-recall.png)","",
        "![Threshold-performance curves](threshold-performance.png)",""]
entries={"SUMMARY.md":"\n".join(lines).encode("utf-8"),
         "validation-operating-points.csv":csv_bytes(all_results),
         "validation-threshold-sweep.csv":csv_bytes(all_curves),
         "provenance.json":(json.dumps({"scope":"TBX11K validation only","rules":CONVENTIONS,
           "validation_count":1239,"tb_positive_count":120,
           "input_sha256":anchors,"review_archive_sha256":review_hash,"improvement_counts":improvements},
           indent=2,ensure_ascii=False)+"\n").encode(),
         "analysis.py":Path(__file__).read_bytes()}
for name,fig in (("precision-recall",pr),("threshold-performance",tp)):
 for fmt in ("png","svg"):
  buf=io.BytesIO();fig.savefig(buf,format=fmt,dpi=210)
  entries[f"{name}.{fmt}"]=buf.getvalue()
 plt.close(fig)
assert all(digest(Path(p).read_bytes())==h for p,h in anchors.items())
with ZipFile(OUT,"x",ZIP_DEFLATED) as z:
 for name,payload in entries.items():z.writestr(name,payload)
with ZipFile(OUT) as z:
 assert set(z.namelist())==set(entries) and z.testzip() is None
 assert all(z.read(k)==v for k,v in entries.items())
print("\n".join(lines[:lines.index("![Precision–recall curves](precision-recall.png)")]))
print(json.dumps({"archive":str(OUT.resolve()),"entries":len(entries),"sha256":digest(OUT.read_bytes()),"comparisons":improvements}))

