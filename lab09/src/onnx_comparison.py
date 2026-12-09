import time
import numpy as np
import torch
import onnxruntime as ort

def run(model,path,sample,warmup,reps):
    sess=ort.InferenceSession(str(path),providers=["CPUExecutionProvider"])
    name=sess.get_inputs()[0].name; x=sample.detach().cpu().numpy().astype(np.float32)
    model.eval()
    with torch.inference_mode():
        model(sample)
        for _ in range(warmup): model(sample)
        tt=[]; to=None
        for _ in range(reps):
            t=time.perf_counter(); to=model(sample).cpu().numpy(); tt.append((time.perf_counter()-t)*1000)
    sess.run(None,{name:x})
    for _ in range(warmup): sess.run(None,{name:x})
    ot=[]; oo=None
    for _ in range(reps):
        t=time.perf_counter(); oo=sess.run(None,{name:x})[0]; ot.append((time.perf_counter()-t)*1000)
    tt=np.asarray(tt); ot=np.asarray(ot); delta=abs(float(np.median(tt))-float(np.median(ot)))
    variability=float(np.sqrt(np.var(tt,ddof=1)+np.var(ot,ddof=1)))
    return {"warmup_runs":warmup,"repetitions":reps,"input_shape":list(x.shape),
            "torch_p50_ms":float(np.median(tt)),"torch_p95_ms":float(np.percentile(tt,95)),
            "torch_std_ms":float(np.std(tt,ddof=1)),
            "onnx_p50_ms":float(np.median(ot)),"onnx_p95_ms":float(np.percentile(ot,95)),
            "onnx_std_ms":float(np.std(ot,ddof=1)),
            "absolute_median_difference_ms":delta,"combined_std_ms":variability,
            "difference_exceeds_combined_std":bool(delta>variability),
            "max_abs_output_difference":float(np.max(np.abs(to-oo))),
            "outputs_close_at_1e-4":bool(np.allclose(to,oo,atol=1e-4,rtol=1e-4)),
            "interpretation_note":"Descriptive variability comparison, not a formal significance test."}
