import time
import torch
from torch.utils.data import DataLoader

def tracker(name, out):
    from codecarbon import EmissionsTracker
    return EmissionsTracker(project_name=name, output_dir=str(out),
                            save_to_file=False, log_level="error")

def training(model_factory, dataset, cfg, out):
    tr=tracker("lab09_training",out); tr.start(); start=time.perf_counter()
    model=model_factory(); opt=torch.optim.Adam(model.parameters(),lr=1e-3)
    loader=DataLoader(dataset,batch_size=int(cfg["training_batch_size"]),shuffle=True,num_workers=0)
    loss_fn=torch.nn.CrossEntropyLoss(); steps=0; model.train()
    for _ in range(int(cfg["training_epochs"])):
        for x,y in loader:
            opt.zero_grad(set_to_none=True); loss=loss_fn(model(x),y); loss.backward(); opt.step(); steps+=1
    duration=time.perf_counter()-start; emissions=tr.stop()
    return {"project":"fresh Fashion-MNIST training run","epochs":int(cfg["training_epochs"]),
            "steps":steps,"duration_seconds":duration,
            "emissions_kg_co2eq":float(emissions) if emissions is not None else None,
            "note":"CodeCarbon estimate for configured epoch count."}

def inference(model,dataset,cfg,out):
    from torch.utils.data import DataLoader
    loader=DataLoader(dataset,batch_size=128,shuffle=False,num_workers=0)
    tr=tracker("lab09_inference",out); tr.start(); start=time.perf_counter()
    seen=0; model.eval()
    with torch.inference_mode():
        for x,_ in loader:
            left=int(cfg["inference_samples"])-seen
            if left<=0: break
            model(x[:left]); seen+=min(len(x),left)
    duration=time.perf_counter()-start; emissions=tr.stop()
    return {"project":"Fashion-MNIST inference run","samples":seen,
            "duration_seconds":duration,
            "emissions_kg_co2eq":float(emissions) if emissions is not None else None,
            "note":"CodeCarbon estimate, not direct wall-power measurement."}
