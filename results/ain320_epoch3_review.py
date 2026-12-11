"""Independent readback and publication package for the matched Epoch 1/3 comparison."""
import csv
import hashlib
import io
import json
import math
import subprocess
from collections import Counter
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.lines import Line2D

ROOT=Path("results/comparative-epoch3")
E1=Path("results/AIN320_Comparative_AB_Heldout_Review.zip")
DEV=Path("results/AIN320_Comparative_ThreeEpoch_Review.zip")
NAMES={"historical":"Historical DenseNet-121","A":"A · ResNet-18","B":"B · Mixed DenseNet-121"}
ORDER=tuple(NAMES)
COHORTS={"tbx11k_test":("TBX11K",1238),"shenzhen_test":("Shenzhen",132),"montgomery_test":("Montgomery",28)}
CLASSES=("healthy","sick_non_tb","tb")
DISPLAY=("Healthy","Sick non-TB","TB")
BKEYS=("accuracy","precision","sensitivity","specificity","f1","auroc")
CKEYS=("precision","recall","specificity","f1")
MKEYS=("accuracy","macro_f1")
LOGITS=("logit_healthy","logit_sick_non_tb","logit_tb")
SAVED={}
def json_file(p):return json.loads(Path(p).read_bytes())
def csv_file(p):
 with Path(p).open(encoding="utf-8-sig",newline="") as f:return list(csv.DictReader(f))
def hash_file(p):
 with Path(p).open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def json_bytes(x):return (json.dumps(x,indent=2,allow_nan=False)+"\n").encode()
def div(x,y):return x/y if y else 0.0
def match(a,b):
 if isinstance(a,dict):
  for k,v in a.items():match(v,b[k])
 elif isinstance(a,list):
  for x,y in zip(a,b,strict=True):match(x,y)
 elif isinstance(a,float):assert math.isclose(a,b,rel_tol=1e-14,abs_tol=1e-15),(a,b)
 else:assert a==b,(a,b)
# Resolve a saved result against its reviewed archive so later comparisons use the same evidence.
def archived(z,p):
 assert z.read(p.as_posix())==p.read_bytes(),p
 return p
def attach(path):
 p=Path(path)
 if p.is_absolute():p=p.relative_to(Path.cwd())
 SAVED[p.as_posix()]=p.read_bytes()
def tabular(name,fields,records):
 f=io.StringIO(newline="")
 writer=csv.writer(f)
 writer.writerow(fields);writer.writerows(records)
 SAVED[name]=f.getvalue().encode("utf-8")
def percent(x):return f"{100*x:.2f}"
def pp(x):return f"{x:+.2f}"
def md(*items):return "| "+" | ".join(map(str,items))+" |"

# Rebuild the classifications from the archived rows before comparing cohorts or drawing the score
# plots.
def verify_rows(path,cohort,cut,expected):
 name=cohort.removesuffix("_test"); rows=csv_file(path)
 assert [(x["sample_id"],int(x["true_class"])) for x in rows]==expected[cohort]
 assert {x["dataset"] for x in rows}<=({name,"tbx11k_internal"} if name=="tbx11k" else {name})
 out=[]
 counts=[[0,0],[0,0]]; multi=[[0]*3 for _ in range(3)]
 for r in rows:
  logits=[float(r[k]) for k in LOGITS]
  assert all(map(math.isfinite,logits))
  a=[math.exp(value-max(logits)) for value in logits]; score=float(r["tb_score"])
  match(a[2]/sum(a),score)
  cls=int(r["true_class"]); pred=int(score>=cut); argmax=max(range(3),key=logits.__getitem__)
  assert (int(r["predicted_tb"]),int(r["argmax_class"]))==(pred,argmax)
  y=int(cls==2);counts[y][pred]+=1;multi[cls][argmax]+=1
  out.append((r["sample_id"],y,score,pred))
 negative=[x[2] for x in out if x[1]==0]
 positive=[x[2] for x in out if x[1]==1]
 (tn,fp),(fn,tp)=counts
 n=len(out)
 result={"binary":{"accuracy":(tn+tp)/n,"precision":div(tp,tp+fp),"sensitivity":tp/(tp+fn),
                 "specificity":tn/(tn+fp),"f1":div(2*tp,2*tp+fp+fn),
                 "auroc":sum((p>q)+0.5*(p==q) for p in positive for q in negative)/(len(positive)*len(negative)),
                 "confusion_matrix":counts,"sample_count":n}}
 if name=="tbx11k":
  per={}
  for k,key in enumerate(CLASSES):
   hit=multi[k][k];actual=sum(multi[k]);called=sum(row[k] for row in multi)
   per[key]={"support":actual,"precision":div(hit,called),"recall":div(hit,actual),
             "specificity":div(n-actual-called+hit,n-actual),"f1":div(2*hit,actual+called)}
  result["three_class"]={"accuracy":sum(multi[k][k] for k in range(3))/n,
   "macro_f1":sum(v["f1"] for v in per.values())/3,"per_class_recall":[v["recall"] for v in per.values()],
   "class_counts":[v["support"] for v in per.values()],"class_names":list(CLASSES),
   "sample_count":n,"confusion_matrix":multi,"zero_division":0}
  result["per_class"]=per
 return result,out

pre=json_file(ROOT/"preflight.json")
assert pre["runner_sha256"]==hash_file("results/ain320_epoch3_evaluation.py")
assert pre["development_archive_sha256"]==hash_file(DEV)
assert pre["epoch1_archive_sha256"]==hash_file(E1)
assert all(hash_file(p)==h for p,h in pre["preserved_input_sha256"].items())
attach(ROOT/"preflight.json")
attach("results/ain320_epoch3_evaluation.py")
attach(__file__)
for p in ("configs/comparative.yaml","configs/m3b.yaml","data/manifests/tbx11k_split.csv",
          "data/manifests/exploratory_external_split.csv",
          "results/ain320-generalization-primary/metrics.json"):
 attach(p)
expected={"tbx11k_test":sorted((x["sample_id"],int(x["internal_label"])) for x in
                             csv_file("data/manifests/tbx11k_split.csv") if x["split"]=="internal_test")}
external=csv_file("data/manifests/exploratory_external_split.csv")
for name in ("shenzhen","montgomery"):
 raw={x["sample_id"]:x for x in csv_file(f"data/manifests/{name}.csv")}
 selected=[x for x in external if x["dataset"]==name and x["split"]=="exploratory_test"]
 assert all(x["checksum_sha256"]==raw[x["sample_id"]]["checksum_sha256"] and
            int(x["training_class"])==2*int(raw[x["sample_id"]]["canonical_label"]) for x in selected)
 expected[f"{name}_test"]=sorted((x["sample_id"],int(x["training_class"])) for x in selected)
for k,(_,n) in COHORTS.items():assert len(expected[k])==len({x for x,_ in expected[k]})==n
assert len({x for ids in expected.values() for x,_ in ids})==1398
hashes={k:hashlib.sha256("\n".join(x for x,_ in ids).encode()).hexdigest() for k,ids in expected.items()}
assert hashes==pre["ordered_partition_id_sha256"]
d={}; samples={}; cutoffs={}; runtime={}
with ZipFile(E1) as z1, ZipFile(DEV) as zd:
 old_verified=json.loads(z1.read("verified-comparison.json"))
 assert hashes==old_verified["ordered_id_sha256"]
 assert set(pre["models"])==set(ORDER)
 for run in ORDER:
  stage=ROOT/run
  r=json_file(stage/"receipt.json")
  assert r["status"]=="passed" and r["phase"]=="complete" and r["run"]==run
  assert r["supervisor"]["worker_exit_code"]==0 and not r["supervisor"]["forced_timeout"]
  assert r["partitions"]=={k:v[1] for k,v in COHORTS.items()} and r["ordered_partition_id_sha256"]==hashes
  assert all(r[k]==v for k,v in pre["models"][run].items())
  assert r["gpu_monitor"]["samples"] and not r["gpu_monitor"]["overheated"]
  assert r["gpu_monitor"]["unavailable_reason"] is None and r["cuda_peak_reserved_bytes"]<=5120*2**20
  peak=max(x["temperature_c"] for x in r["gpu_monitor"]["samples"]); assert peak<80
  runtime[run]={"supervisor_seconds":r["supervisor"]["duration_seconds_including_imports"],
   "peak_gpu_c":peak,"peak_reserved_mib":r["cuda_peak_reserved_bytes"]/2**20}
  for p,h in r["review_member_sha256"].items():
   pt=archived(zd,Path(p)); assert hash_file(pt)==h
   attach(pt)
  final=Path("results/comparative-extension")/run/"epoch-03"
  assert r["checkpoint_sha256"]==hash_file(final/"best.pt")
  t=json_file(final/"threshold.json");assert t["partition"]=="validation" and t["epoch"]==3
  assert r["threshold"]==t["threshold"] and r["threshold_sha256"]==hash_file(final/"threshold.json")
  old_key="reference" if run=="historical" else run
  old=Path("results/comparative")/("reference" if run=="historical" else f"{run}/evaluate")
  for p in (stage/"receipt.json",stage/"metrics.json",ROOT/f"{run}.log",archived(z1,old/"metrics.json")):attach(p)
  if run!="historical":
   attach(archived(z1,old/"receipt.json"))
   attach(archived(z1,Path("results/comparative")/run/"develop/threshold.json"))
  cutoffs[run]={"1":old_verified["thresholds"][old_key],"3":r["threshold"]}
  for epoch,location in (("1",old),("3",stage)):
   d[run,epoch]={};samples[run,epoch]={}
   raw=json_file(location/"metrics.json")
   if run=="historical" and epoch=="1":
    assert raw["threshold"]==cutoffs[run][epoch]
    raw=raw["datasets"]
   for cohort in COHORTS:
    path=location/f"{cohort}.csv"
    if epoch=="1":archived(z1,path)
    attach(path)
    values,points=verify_rows(path,cohort,cutoffs[run][epoch],expected)
    match({k:v for k,v in values.items() if k!="per_class"},raw[cohort])
    if epoch=="1":match(values,old_verified["results"][old_key][cohort])
    d[run,epoch][cohort]=values;samples[run,epoch][cohort]=points

def diff(a,b,keys):return {k:100*(b[k]-a[k]) for k in keys}
data={}; distributions=[]; paired=[]
for run in ORDER:
 a,b=d[run,"1"],d[run,"3"]
 data[run]={"epochs":{e:d[run,e] for e in ("1","3")},"delta_pp":{
  "binary":{k:diff(a[k]["binary"],b[k]["binary"],BKEYS) for k in COHORTS},
  "three_class":diff(a["tbx11k_test"]["three_class"],b["tbx11k_test"]["three_class"],MKEYS),
  "per_class":{k:diff(a["tbx11k_test"]["per_class"][k],b["tbx11k_test"]["per_class"][k],CKEYS) for k in CLASSES}}}
 for cohort in COHORTS:
  old,new=(samples[run,e][cohort] for e in ("1","3"))
  for y in (0,1):
   before=[x for x in old if x[1]==y]; after=[x for x in new if x[1]==y]
   assert [x[0] for x in before]==[x[0] for x in after]
   for e,items in (("1",before),("3",after)):
    v=np.array([x[2] for x in items]); qs=np.quantile(v,[0,.1,.5,.9,1])
    distributions.append(dict(zip(("run","cohort","epoch","true_tb","n","threshold","called_tb",
               "min","p10","median","p90","max"),(run,cohort,int(e),y,len(items),cutoffs[run][e],sum(x[3] for x in items),*map(float,qs)))))
   flips=Counter((x[3],z[3]) for x,z in zip(before,after,strict=True))
   delta=np.array([z[2]-x[2] for x,z in zip(before,after,strict=True)])
   paired.append({"run":run,"cohort":cohort,"true_tb":y,"n":len(before),
                  "median_paired_score_delta":float(np.median(delta)),
                  "neg_to_neg":flips[0,0],"neg_to_tb":flips[0,1],"tb_to_neg":flips[1,0],"tb_to_tb":flips[1,1]})
SAVED["verified-epoch-comparison.json"]=json_bytes({"thresholds":cutoffs,"ordered_partition_id_sha256":hashes,
  "evaluation_runtime":runtime,"models":data,"score_distributions":distributions,"paired_label_flips":paired})
for name,records in (("score-distributions",distributions),("paired-score-shifts",paired)):
 keys=list(records[0]); tabular("tables/"+name+".csv",keys,([r[k] for k in keys] for r in records))
binary=[]; delta_b=[]; multi=[]; per=[]
for cohort in COHORTS:
 for run in ORDER:
  for e in ("1","3"):
   m=d[run,e][cohort]["binary"]
   binary.append((COHORTS[cohort][0],run,e,m["sample_count"],*(m[k] for k in BKEYS),*(x for r in m["confusion_matrix"] for x in r)))
  delta_b.append((COHORTS[cohort][0],run,*(data[run]["delta_pp"]["binary"][cohort][k] for k in BKEYS)))
for run in ORDER:
 for e in ("1","3"):
  x=d[run,e]["tbx11k_test"]; m=x["three_class"]
  multi.append((run,e,m["sample_count"],*(m[k] for k in MKEYS),*(v for row in m["confusion_matrix"] for v in row)))
  for k,v in x["per_class"].items():per.append((run,e,k,v["support"],*(v[s] for s in CKEYS)))
tabular("tables/binary-metrics.csv",("cohort","model","epoch","n",*BKEYS,"tn","fp","fn","tp"),binary)
tabular("tables/binary-differences-pp.csv",("cohort","model",*BKEYS),delta_b)
tabular("tables/three-class-metrics.csv",("model","epoch","n",*MKEYS,*(f"true_{a}_pred_{b}" for a in CLASSES for b in CLASSES)),multi)
tabular("tables/three-class-per-class.csv",("model","epoch","class","support",*CKEYS),per)

plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,
                     "pdf.fonttype":42,"figure.facecolor":"white","axes.titleweight":"bold"})
model_colors={"historical":"#58687b","A":"#20629e","B":"#007b67"}
class_colors={0:"#20629e",1:"#b74f1b"}
labels={"historical":"Historical DenseNet-121","A":"Run A · ResNet-18","B":"Run B · Mixed DenseNet-121"}
INK="#172c43"
def export_pages(name,figs):
 buf=io.BytesIO()
 with PdfPages(buf,metadata={"Title":name,"Subject":"AIN 320 matched reserved-cohort evaluation"}) as pdf:
  for fig in figs:pdf.savefig(fig)
 SAVED["publication/"+name+".pdf"]=buf.getvalue()
def export_png(name,fig):
 buf=io.BytesIO();fig.savefig(buf,format="png",dpi=260,facecolor="white")
 SAVED["publication/"+name+".png"]=buf.getvalue()
def page(title,sub):
 fig=plt.figure(figsize=(11.7,8.3))
 fig.text(.065,.936,"AIN 320  /  MATCHED HELD-OUT COMPARISON",fontsize=10,fontweight="bold",color="#20629e")
 fig.text(.065,.886,title,fontsize=23,fontweight="bold",color=INK)
 fig.text(.065,.845,sub,fontsize=10,color=INK)
 return fig
def table(fig,box,headers,values,widths):
 ax=fig.add_axes(box);ax.set_axis_off()
 tab=ax.table(cellText=values,colLabels=headers,cellLoc="right",colLoc="right",colWidths=widths,bbox=(0,0,1,1))
 tab.auto_set_font_size(False);tab.set_fontsize(9.2)
 for (r,k),cell in tab.get_celld().items():
  cell.set_linewidth(0.45);cell.set_edgecolor("#d4e0e8");cell.visible_edges="B"
  text=cell.get_text();text.set_color(INK)
  if k==0:text.set_ha("left")
  if r==0:text.set_fontweight("bold");cell.set_linewidth(1.0);cell.set_edgecolor("#50718c")
 return tab

fig1=page("Binary tuberculosis classification","Each epoch uses its own frozen TBX11K-validation threshold on the same reserved images.")
bvalues=[]
for cohort,run,e,n,*nums in binary:
 bvalues.append((cohort,run,e,n,*(percent(x) for x in nums[:6])," / ".join(map(str,nums[6:]))))
table(fig1,[.065,.14,.87,.66],["Cohort","Model","Epoch","n","Acc.","Prec.","Sens.","Spec.","F1","AUROC","TN / FP / FN / TP"],bvalues,
      [.12,.10,.065,.065,.075,.075,.075,.075,.075,.085,.19])
fig1.text(.065,.085,"Rates and AUROC are on a 0-100 scale. The historical model is labeled Historical in the archive tables and summary.",fontsize=9,color=INK)
fig2=page("Changes across epochs and internal classification","Differences are Epoch 3 minus Epoch 1 on the same images. The matched comparison is exploratory.")
small=[(cohort,run,*(pp(v) for v in nums)) for cohort,run,*nums in delta_b]
table(fig2,[.065,.52,.87,.29],["Cohort","Model","Acc. Δ","Prec. Δ","Sens. Δ","Spec. Δ","F1 Δ","AUROC Δ"],small,[.19,.16,.11,.11,.11,.11,.10,.11])
fig2.text(.065,.465,"TBX11K three-class argmax performance",fontsize=14,fontweight="bold",color=INK)
mvalues=[(run,e,percent(acc),percent(f1),"  /  ".join(" ".join(str(m[i+j]) for j in range(3)) for i in (0,3,6)))
         for run,e,n,acc,f1,*m in multi]
table(fig2,[.065,.165,.87,.26],["Model","Epoch","Accuracy","Macro-F1","Confusion matrix rows"],mvalues,[.19,.09,.15,.15,.42])
fig2.text(.065,.09,"Δ denotes percentage-point changes. Confusion rows are true classes and columns are predicted classes.",fontsize=9,color=INK)
fig2.text(.065,.066,"Class order is Healthy, Sick non-TB, TB. AUROC is multiplied by 100 before calculating differences.",fontsize=9,color=INK)
fig3=page("TBX11K per-class results","One-vs-rest precision, recall, specificity, and F1 from the three-class argmax output.")
pvalues=[(names, e, DISPLAY[CLASSES.index(k)],n,*(percent(x) for x in nums)) for names,e,k,n,*nums in per]
table(fig3,[.065,.14,.87,.66],["Model","Epoch","Class","Support","Precision","Recall","Specificity","F1"],pvalues,[.14,.08,.21,.11,.115,.115,.115,.115])
fig3.text(.065,.085,"Class supports are identical across epochs and models. Model A is ResNet-18. Model B is mixed-source DenseNet-121.",fontsize=9,color=INK)
export_pages("comparison-tables",[fig1,fig2,fig3])
for fig in (fig1,fig2,fig3):plt.close(fig)

performance,axes=plt.subplots(2,3,figsize=(11.1,6.65),sharey=True)
performance.subplots_adjust(left=.08,right=.97,top=.81,bottom=.165,wspace=.16,hspace=.52)
performance.suptitle("Binary performance on matched images",x=.08,y=.97,ha="left",fontweight="bold",fontsize=19,color=INK)
performance.text(.08,.891,"Each line connects the same model at Epochs 1 and 3 on identical reserved images.",fontsize=10,color=INK)
for j,(key,(name,n)) in enumerate(COHORTS.items()):
 for i,metric in enumerate(("accuracy","auroc")):
  ax=axes[i,j]; ax.set_title(f"{name} (n={n})" if i==0 else name,fontsize=11)
  ax.set_ylim(0,103);ax.set_xlim(.83,3.17);ax.set_xticks([1,3],["Epoch 1","Epoch 3"])
  ax.set_yticks([0,25,50,75,100]);ax.grid(axis="y",alpha=.22)
  if j==0:ax.set_ylabel("Accuracy (%)" if i==0 else "AUROC × 100",fontweight="bold")
  for run in ORDER:
   val=[100*d[run,e][key]["binary"][metric] for e in ("1","3")]
   ax.plot([1,3],val,marker="o",linewidth=2,color=model_colors[run],label=labels[run])
performance.legend(*axes[0,0].get_legend_handles_labels(),loc="lower center",ncol=3,frameon=False,bbox_to_anchor=(.52,.065))
performance.text(.08,.026,"AUROC describes score ranking. Accuracy uses the frozen threshold for each model and epoch.",fontsize=9,color=INK)

ecdf,axes=plt.subplots(3,3,figsize=(10.9,8.05),sharex=True,sharey=True)
ecdf.subplots_adjust(left=.093,right=.975,top=.824,bottom=.17,wspace=.15,hspace=.27)
ecdf.suptitle("TB score distributions by source and true label",x=.093,y=.974,ha="left",fontweight="bold",fontsize=19,color=INK)
ecdf.text(.093,.915,"Empirical cumulative distributions with frozen threshold markers. A curve farther right indicates higher scores.",fontsize=9.5,color=INK)
for i,(cohort,(name,n)) in enumerate(COHORTS.items()):
 for j,run in enumerate(ORDER):
  ax=axes[i,j]
  if i==0:ax.set_title(labels[run],fontsize=10)
  if j==0:ax.set_ylabel(f"{name} (n={n})\nCumulative fraction",fontsize=9.5)
  ax.set_xlim(0,1);ax.set_ylim(0,1.02);ax.set_xticks([0,.25,.5,.75,1]);ax.set_yticks([0,.5,1]);ax.grid(alpha=.18)
  for e,style in (("1","--"),("3","-")):
   ax.axvline(cutoffs[run][e],color="#444",ls=style,lw=1,alpha=.75)
   for y in (0,1):
    vals=sorted(x[2] for x in samples[run,e][cohort] if x[1]==y)
    ax.step([0,*vals,1],[0,*[k/len(vals) for k in range(1,len(vals)+1)],1],where="post",color=class_colors[y],ls=style,lw=1.65)
  if i==2:ax.set_xlabel("TB softmax score")
legend=[Line2D([],[],color=class_colors[0],label="True non-TB"),Line2D([],[],color=class_colors[1],label="True TB"),
        Line2D([],[],color="#444",ls="--",label="Epoch 1"),Line2D([],[],color="#444",label="Epoch 3")]
ecdf.legend(handles=legend,loc="lower center",ncol=4,frameon=False,bbox_to_anchor=(.53,.075))
ecdf.text(.093,.03,"Vertical lines are the corresponding epoch cutoffs. Scores are softmax outputs.",fontsize=9,color=INK)

mont,axes=plt.subplots(1,3,figsize=(11.05,4.85),sharex=True,sharey=True)
mont.subplots_adjust(left=.085,right=.97,top=.76,bottom=.26,wspace=.16)
mont.suptitle("Montgomery · paired scores for the same 28 images",x=.085,y=.965,ha="left",fontweight="bold",fontsize=18,color=INK)
mont.text(.085,.875,"Each dot is one image. The vertical and horizontal lines show the Epoch 1 and Epoch 3 cutoffs.",fontsize=9.8,color=INK)
for j,run in enumerate(ORDER):
 ax=axes[j]; ax.set_title(labels[run],fontsize=10)
 ax.set(xlim=(-.026,1.026),ylim=(-.026,1.026),xticks=[0,.25,.5,.75,1],yticks=[0,.25,.5,.75,1],xlabel="Epoch 1 TB score")
 if j==0:ax.set_ylabel("Epoch 3 TB score")
 ax.grid(alpha=.17)
 ax.plot([0,1],[0,1],ls=":",color="#888",lw=1)
 ax.axvline(cutoffs[run]["1"],color="#444",ls="--",lw=1)
 ax.axhline(cutoffs[run]["3"],color="#444",lw=1)
 old,new=(samples[run,e]["montgomery_test"] for e in ("1","3"))
 for y in (0,1):
  pts=[(a[2],b[2]) for a,b in zip(old,new,strict=True) if a[1]==y]
  ax.scatter(*zip(*pts),s=24,c=class_colors[y],alpha=.83,marker="o" if y==0 else "^",edgecolors="white",linewidths=.4,zorder=4)
mont.legend(handles=[Line2D([],[],ls="",marker="o",color=class_colors[0],label="True non-TB (16)"),
                     Line2D([],[],ls="",marker="^",color=class_colors[1],label="True TB (12)")],
            loc="lower center",ncol=2,frameon=False,bbox_to_anchor=(.53,.093))
mont.text(.085,.033,"Positions above the horizontal line are TB decisions at Epoch 3. The dotted diagonal shows equal scores.",fontsize=9,color=INK)
export_pages("comparison-figures",[performance,ecdf,mont])
for name,fig in (("binary-performance",performance),("score-distributions",ecdf),("montgomery-paired-scores",mont)):
 export_png(name,fig);plt.close(fig)

lines=["# AIN 320 matched held-out Epoch 1 and Epoch 3 evaluation","",
       "December 5, 2026. Scope is the frozen comparison subsets with 1,238 TBX11K, 132 Shenzhen, and 28 Montgomery images. Each row uses the model and epoch's own frozen validation cutoff. The historical full-cohort evaluation, which used 662 Shenzhen and 138 Montgomery images, remains separate under results/ain320-generalization-primary/. Its original metrics JSON is included for provenance.","",
       "## Binary performance and paired differences","",
       "Rates and AUROC are on a 0–100 scale. Confusion counts are TN / FP / FN / TP. Every difference is Epoch 3 minus Epoch 1, calculated before rounding.","",
       "| Cohort | Model | Epoch | n | Accuracy | Precision | Sensitivity | Specificity | F1 | AUROC | TN / FP / FN / TP |",
       "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"]
for cohort,run,e,n,*vals in binary:
 lines.append(md(cohort,NAMES[run],e,n,*(percent(v) for v in vals[:6])," / ".join(map(str,vals[6:]))))
lines+=["","| Cohort | Model | Δ accuracy | Δ precision | Δ sensitivity | Δ specificity | Δ F1 | Δ AUROC × 100 |",
       "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
for cohort,model,*vals in delta_b:lines.append(md(cohort,NAMES[model],*(pp(v) for v in vals)))
lines+=["","## TBX11K three-class results","",
       "| Model | Epoch 1 accuracy | Epoch 3 accuracy | Δ accuracy | Epoch 1 macro-F1 | Epoch 3 macro-F1 | Δ macro-F1 |",
       "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
for run in ORDER:
 before,after=(d[run,e]["tbx11k_test"]["three_class"] for e in ("1","3"))
 lines.append(md(NAMES[run],percent(before["accuracy"]),percent(after["accuracy"]),pp(100*(after["accuracy"]-before["accuracy"])),
                 percent(before["macro_f1"]),percent(after["macro_f1"]),pp(100*(after["macro_f1"]-before["macro_f1"]))))
lines+=["","The publication tables and comparison JSON contain the three-class matrices and per-class precision, recall, specificity and F1. Rows are true classes and columns are predictions, both ordered Healthy / Sick non-TB / TB.","",
       "## TB score distribution by source","",
       "The table shows class medians, with the frozen cutoff for reference. The complete score summaries give min, 10th percentile, median, 90th percentile, max, and positive calls by true class. The paired Montgomery plot shows score movement for each reserved image.","",
       "| Cohort | Model | Non-TB median E1 → E3 | TB median E1 → E3 | Cutoff E1 → E3 |",
       "| --- | --- | ---: | ---: | ---: |"]
dist={(x["run"],x["cohort"],x["epoch"],x["true_tb"]):x for x in distributions}
for cohort,(name,_) in COHORTS.items():
 for run in ORDER:
  med=lambda y:" → ".join(f"{dist[run,cohort,e,y]['median']:.4f}" for e in (1,3))
  cut=" → ".join(f"{cutoffs[run][e]:.4f}" for e in ("1","3"))
  lines.append(md(name,NAMES[run],med(0),med(1),cut))
lines+=["","### Montgomery operating points",""]
for run in ORDER:
 a,b=(d[run,e]["montgomery_test"]["binary"] for e in ("1","3"))
 pairs=[p for p in paired if p["run"]==run and p["cohort"]=="montgomery_test"]
 neg,pos=pairs
 lines.append(f"- **{NAMES[run]}** False positives changed from {a['confusion_matrix'][0][1]}/16 to {b['confusion_matrix'][0][1]}/16 and true positives from {a['confusion_matrix'][1][1]}/12 to {b['confusion_matrix'][1][1]}/12. Paired median score changes were {neg['median_paired_score_delta']:+.4f} for non-TB and {pos['median_paired_score_delta']:+.4f} for TB. AUROC changed by {pp(100*(b['auroc']-a['auroc']))} points on the 0–100 scale.")
lines+=["","Differences in ranking and in cutoff-based decisions answer different questions. Score distributions and cutoff movement are descriptive. The 28-image Montgomery subset is small. All held-out subsets were previously observed at Epoch 1, and B trained on different images from Shenzhen and Montgomery. The three-epoch comparison is exploratory. Patient-level independence and cross-driver bitwise equivalence remain unverified.","",
       "## Verification","",
       "Independent readback checked every ordered ID and label, recomputed softmax from logits, reproduced every decision, confusion count and metric, and confirmed Epoch 1 evidence against its reviewed ZIP. The Epoch 3 exports were selected by validation macro-F1 and authenticated against their checkpoint and threshold chains before inference. Pre-run hashes verified the original full-cohort and prior development evidence after inference.",""]
SAVED["SUMMARY.md"]="\n".join(lines).encode()
subprocess.run(["git","diff","--exit-code"],check=True)
subprocess.run(["git","diff","--cached","--check"],check=True)
# Write the review archive only after the prediction checks above have succeeded.
out=Path("results/AIN320_Comparative_Epoch3_Heldout_Review.zip")
with ZipFile(out,"x",ZIP_DEFLATED) as z:
 for name,content in SAVED.items():z.writestr(name,content)
with ZipFile(out) as z:
 assert z.testzip() is None and set(z.namelist())==set(SAVED)
 assert all(z.read(k)==v for k,v in SAVED.items())
print("\n".join(lines))
print(json.dumps({"archive":str(out.resolve()),"files":len(SAVED),"sha256":hash_file(out),"runtime":runtime}))

