"""Supervised inference for the three validation-selected Epoch 3 exports."""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
from pathlib import Path
from zipfile import ZipFile

from scripts import comparative_extension as ext
from src.training import comparative as c
from src.data.comparative import load_partitions
from src.data.transforms import seed_everything
from src.training.baseline import SessionConfig
from src.training.full_data import check_telemetry, digest_state, monitor_receipt
from src.training.pilot import check_resources, state_sha256
from src.training.preflight import supervise, write_receipt
from src.training.receipt_io import exception_details
from src.training.smoke import GPUMonitor

torch = c.torch
OUT = Path("results/comparative-epoch3")
DEVELOPMENT = Path("results/AIN320_Comparative_ThreeEpoch_Review.zip")
EPOCH1 = Path("results/AIN320_Comparative_AB_Heldout_Review.zip")
DEVELOPMENT_SHA = "13cea18eed3efaea4d27738454a9458fac52253493764d086abe317c5bec1e9f"
EPOCH1_SHA = "9907156b359ffd76a84474f90dbf0d41bf1f1ed7a3b91ea86822db1e84de733c"
RUNS = ("A", "B", "historical")
PARTS = ("tbx11k_test", "shenzhen_test", "montgomery_test")

def auth(run, live):
    state, config, _ = ext.authenticate(run, live)
    expected = state["binding"]
    group = ext.ROOT/run
    ext.pinned(DEVELOPMENT, DEVELOPMENT_SHA)
    anchors = {}
    with ZipFile(DEVELOPMENT) as z:
        for phase in ("readiness-final", "epoch-02", "epoch-03"):
            for name in (("receipt.json",) if phase == "readiness-final" else
                         ("receipt.json", "threshold.json", "validation.csv")):
                p = group/phase/name
                h = hashlib.sha256(z.read(p.as_posix())).hexdigest()
                ext.pinned(p,h)
                anchors[p.as_posix()] = h
    rr = c.completed_receipt(group/"readiness-final",expected,run)
    second = c.completed_receipt(group/"epoch-02",expected,run)
    third = c.completed_receipt(group/"epoch-03",expected,run)
    ext.require(rr["completed_epoch"] == 1, "Invalid readiness origin")
    history = state["history"]
    # Link each receipt to the previous history. A matching epoch number alone would not catch a
    # different training run.
    for epoch,r in ((2,second),(3,third)):
        folder = group/f"epoch-{epoch:02}"
        ext.require(r["completed_epoch"] == epoch and r["checkpoint_restored_exactly"]
                    and r["checkpoint_usable"] and r["history"][:-1] == history
                    and r["optimizer_steps"] == epoch*(3210 if run=="B" else 2890),
                    "Invalid continuation chain")
        for k in ("best","latest"):
            p=folder/f"{k}.pt"; spec=r["checkpoints"][k]
            ext.pinned(p,spec["sha256"])
            ext.require(p.stat().st_size==spec["bytes"],"Checkpoint size changed")
        history=r["history"]
    folder=group/"epoch-03"
    # Check the continuation state and the smaller inference export against the same validation
    # decision.
    latest=ext.checked_state(folder/"latest.pt")
    best=torch.load(folder/"best.pt",map_location="cpu",weights_only=True)
    threshold=ext.read(ext.pinned(folder/"threshold.json",third["threshold_sha256"]))
    ext.pinned(folder/"validation.csv",threshold["predictions_sha256"])
    ext.require(third["best_epoch"]==best["selected_epoch"]==3
                and best["binding"]==latest["binding"]==expected
                and latest["completed_epochs"]==3 and latest["history"]==history
                and latest["m3b_controller"]["experiment_id"]==best["experiment_id"]
                and latest["m3b_controller"]["termination_reason"]=="max_epochs"
                and best["validation"]==latest["best_validation"]==third["validation"]
                and digest_state(best["model_state"])==best["model_state_sha256"]
                ==digest_state(dict(latest["model_state"]))==digest_state(latest["best_model_state"]),
                "Epoch 3 was not the authenticated best export")
    ext.require(threshold["epoch"]==3 and threshold["partition"]=="validation"
                and threshold["status"]=="selected" and threshold["precision"]>=0.8
                and 0<=threshold["threshold"]<=1
                and threshold["latest_sha256"]==third["checkpoints"]["latest"]["sha256"]
                and threshold["current_model_sha256"]==latest["model_sha256"],
                "Invalid frozen development cutoff")
    record={"run":run,"checkpoint_sha256":third["checkpoints"]["best"]["sha256"],
            "threshold_sha256":third["threshold_sha256"],"threshold":threshold["threshold"],
            "review_member_sha256":anchors,"binding":expected}
    return best["model_state"], threshold, config, record

def execute(run, out, receipt):
    device=torch.device("cuda")
    torch.set_num_threads(2)
    seed_everything(42)
    session=SessionConfig()
    monitor=GPUMonitor(session.stop_temperature_c)
    start=time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    monitor.start()
    def guard():
        check_resources(monitor,device,session,start)
        check_telemetry(monitor)
    try:
        live=ext.environment(device)
        weights, threshold, config, record=auth(run,live)
        preflight=ext.read(OUT/"preflight.json")
        ext.require(record==preflight["models"][run],"Authenticated artifacts changed since preflight")
        receipt.update(record, phase="heldout_input_verification")
        raw,group,_=c.settings("A" if run=="historical" else run)
        groups=load_partitions(raw,group)
        reserved={k:groups[k] for k in PARTS}
        ordered={k:c.ordered_id_sha256(v) for k,v in reserved.items()}
        ext.require(ordered==preflight["ordered_partition_id_sha256"],"Evaluation membership drifted")
        receipt["ordered_partition_id_sha256"]=ordered
        receipt["partitions"]={k:len(v) for k,v in reserved.items()}
        for records in reserved.values():
            for row in records:
                guard()
                ext.pinned(row.image_path,row.checksum_sha256)
        model=c.MODELS[config.architecture][0](pretrained=False,device=device)
        model.load_state_dict(weights,strict=True)
        ext.require(state_sha256(model)==threshold["current_model_sha256"],"Loaded model does not match threshold")
        loaders,_=c.loaders_for(reserved,config)
        result={}
        for k,loader in loaders.items():
            started=time.perf_counter()
            receipt["phase"]=k
            rows=c.predict(model,loader,device,guard)
            c.save_predictions(out/f"{k}.csv",rows,record["threshold"])
            result[k]=c.summarize(rows,record["threshold"],internal=k=="tbx11k_test")
            result[k]["wall_seconds"]=time.perf_counter()-started
            print(k,len(rows),flush=True)
        write_receipt(out/"metrics.json",result)
        guard()
    finally:
        monitor.stop()
        monitor_receipt(receipt,monitor,device)
        check_telemetry(monitor)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("run",nargs="?",choices=RUNS)
    p.add_argument("--worker",action="store_true")
    args=p.parse_args()
    if args.worker:
        ext.require(os.environ.get("M3A_SUPERVISED")=="1" and args.run,"Use the supervised entry point")
        out=OUT/args.run;out.mkdir(exist_ok=False)
        receipt={"run":args.run,"status":"failed","phase":"authentication"}
        try:
            execute(args.run,out,receipt)
            receipt.update(status="passed",phase="complete")
        except (Exception,KeyboardInterrupt) as error:
            receipt["exception"]=exception_details(error)
            traceback.print_exc()
        write_receipt(out/"receipt.json",receipt)
        return int(receipt["status"]!="passed")
    ext.require(args.run is None,"Start the complete verified sequence without a run argument")
    ext.pinned(EPOCH1,EPOCH1_SHA)
    torch.set_num_threads(2)
    live=ext.environment(torch.device("cuda"))
    raw,entry,_=c.settings("A")
    groups=load_partitions(raw,entry)
    ordered={k:c.ordered_id_sha256(groups[k]) for k in PARTS}
    with ZipFile(EPOCH1) as z:
        verified=json.loads(z.read("verified-comparison.json"))
    ext.require(ordered==verified["ordered_id_sha256"],"Partition differs from the Epoch 1 comparison")
    for path,digest in verified["preserved_input_sha256"].items():
        ext.pinned(Path(path),digest)
    snapshots={}
    for run in RUNS:
        _, _, _, record=auth(run,live)
        snapshots[run]=record
        print("Authenticated",run,record["checkpoint_sha256"],record["threshold"],flush=True)
    OUT.mkdir(exist_ok=False)
    write_receipt(OUT/"preflight.json",{"models":snapshots,"ordered_partition_id_sha256":ordered,
                 "epoch1_archive_sha256":EPOCH1_SHA,"development_archive_sha256":DEVELOPMENT_SHA,
                 "preserved_input_sha256":verified["preserved_input_sha256"],
                 "runner_sha256":c.file_sha256(Path(__file__))})
    for run in RUNS:
        receipt=supervise([sys.executable,"-B","-m","results.ain320_epoch3_evaluation",run,"--worker"],
                          OUT/run,max_seconds=3600,cwd=Path.cwd())
        print(run,receipt["status"],receipt.get("exception"),receipt.get("supervisor"),flush=True)
        if receipt["status"]!="passed":return 1
    return 0

if __name__=="__main__":
    raise SystemExit(main())

