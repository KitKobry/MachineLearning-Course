import json, random, sys
from pathlib import Path
import numpy as np
import torch, yaml
from torch import nn
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
LAB=HERE.parent
sys.path.insert(0,str(HERE))
from benchmark import latency,throughput,thread_scaling,hardware_info,write_json,write_csv
from roofline import run as roofline_run
from energy import training as energy_training, inference as energy_inference
from onnx_comparison import run as onnx_run

class FashionCNN(nn.Module):
    def __init__(self,channels=(32,64,128),hidden=512,num_classes=10):
        super().__init__(); a,b,c=map(int,channels)
        self.conv1=nn.Conv2d(1,a,3,padding=1); self.conv2=nn.Conv2d(a,b,3,padding=1)
        self.conv3=nn.Conv2d(b,c,3,padding=1); self.relu=nn.ReLU(inplace=True)
        self.pool=nn.MaxPool2d(2); self.adaptive=nn.AdaptiveAvgPool2d((4,4))
        self.fc1=nn.Linear(c*16,int(hidden)); self.fc2=nn.Linear(int(hidden),int(num_classes))
    def forward(self,x):
        x=self.pool(self.relu(self.conv1(x))); x=self.pool(self.relu(self.conv2(x)))
        x=self.pool(self.relu(self.conv3(x))); x=self.adaptive(x)
        x=torch.flatten(x,1); return self.fc2(self.relu(self.fc1(x)))

def main():
    cfg=yaml.safe_load((LAB/"config.yaml").read_text(encoding="utf-8"))
    random.seed(cfg["seed"]); np.random.seed(cfg["seed"]); torch.manual_seed(cfg["seed"])
    out=LAB/cfg["paths"]["results_dir"]; figs=LAB/cfg["paths"]["figures_dir"]
    out.mkdir(exist_ok=True); figs.mkdir(exist_ok=True)
    ckpt=(LAB/cfg["paths"]["baseline_checkpoint"]).resolve()
    onnx=(LAB/cfg["paths"]["onnx_model"]).resolve()
    if not ckpt.exists(): raise FileNotFoundError(f"Lab 7 checkpoint missing: {ckpt}")
    if not onnx.exists(): raise FileNotFoundError(f"Lab 8 ONNX missing: {onnx}")
    state=torch.load(ckpt,map_location="cpu",weights_only=False)
    state=state.get("model_state_dict",state.get("state_dict",state))
    channels=(state["conv1.weight"].shape[0],state["conv2.weight"].shape[0],state["conv3.weight"].shape[0])
    hidden=state["fc1.weight"].shape[0]
    model=FashionCNN(channels,hidden,cfg["model"]["num_classes"]); model.load_state_dict(state); model.eval()
    tf=transforms.Compose([transforms.ToTensor(),transforms.Normalize((cfg["dataset"]["mean"],),(cfg["dataset"]["std"],))])
    data=(LAB/cfg["dataset"]["root"]).resolve()
    train=datasets.FashionMNIST(str(data),train=True,download=cfg["dataset"]["download"],transform=tf)
    test=datasets.FashionMNIST(str(data),train=False,download=cfg["dataset"]["download"],transform=tf)
    sample=test[0][0].unsqueeze(0); batch=torch.stack([test[i][0] for i in range(128)])
    b=cfg["benchmark"]; hw=hardware_info()
    protocol={"workload":"single-sample Fashion-MNIST CNN inference","seed":cfg["seed"],
      "warmup_runs":b["warmup_runs"],"repetitions":b["repetitions"],
      "batch_sizes":b["batch_sizes"],"thread_counts":b["thread_counts"],"hardware":hw,
      "controlled_conditions":"Connect laptop to power, close unnecessary apps, keep power mode fixed."}
    (out/"benchmark_protocol.md").write_text("# Benchmark protocol\\n\\n```json\\n"+json.dumps(protocol,indent=2)+"\\n```\\n",encoding="utf-8")
    lat,latvals=latency(model,sample,b["warmup_runs"],b["repetitions"]); write_json(lat,out/"latency_percentiles.json")
    plt.figure(); plt.hist(latvals,bins=20); plt.xlabel("Latency (ms)"); plt.ylabel("Frequency"); plt.title("Single-sample latency"); plt.tight_layout(); plt.savefig(figs/"latency_histogram.png",dpi=160); plt.close()
    thr=throughput(model,batch,b["batch_sizes"],b["warmup_runs"],b["throughput_repetitions"]); write_csv(thr,out/"throughput.csv")
    plt.figure(); plt.plot([r["batch_size"] for r in thr],[r["throughput_images_per_second"] for r in thr],marker="o"); plt.xlabel("Batch size"); plt.ylabel("Images/second"); plt.title("Throughput scaling"); plt.tight_layout(); plt.savefig(figs/"throughput.png",dpi=160); plt.close()
    th=thread_scaling(model,sample,b["thread_counts"],b["warmup_runs"],b["repetitions"]); write_csv(th,out/"thread_scaling.csv")
    plt.figure(); plt.plot([r["threads"] for r in th],[r["speedup_vs_one_thread"] for r in th],marker="o",label="Measured"); plt.plot([r["threads"] for r in th],[r["ideal_linear_speedup"] for r in th],"--",label="Ideal"); plt.xlabel("CPU threads"); plt.ylabel("Speedup"); plt.legend(); plt.tight_layout(); plt.savefig(figs/"thread_scaling.png",dpi=160); plt.close()
    roof=roofline_run(b); write_csv(roof,out/"roofline.csv")
    energy={}
    if cfg["energy"]["enabled"]:
        try:
            factory=lambda:FashionCNN(channels,hidden,cfg["model"]["num_classes"])
            energy["training"]=energy_training(factory,train,cfg["energy"],out)
            energy["inference"]=energy_inference(model,test,cfg["energy"],out)
            energy["status"]="ok"
        except Exception as e:
            energy={"status":"error","error":repr(e)}; print("[WARNING] CodeCarbon:",e)
    write_json(energy,out/"energy_carbon.json")
    try:
        onx=onnx_run(model,onnx,sample,b["warmup_runs"],b["repetitions"]); onx["status"]="ok"
    except Exception as e:
        onx={"status":"error","error":repr(e)}; print("[WARNING] ONNX comparison:",e)
    write_json(onx,out/"onnx_comparison.json")
    summary={"lab":9,"hardware":hw,"latency":lat,"throughput":thr,"thread_scaling":th,
             "roofline":roof,"energy_status":energy.get("status"),"onnx_status":onx.get("status")}
    write_json(summary,out/"summary.json")
    print(json.dumps(summary,indent=2)); print("\\nLab 9 benchmarks completed. Inspect results/ and figures/.")

if __name__=="__main__": main()
