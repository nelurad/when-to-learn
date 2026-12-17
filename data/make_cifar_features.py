"""Download Split CIFAR-10/100 from Hugging Face (uoft-cs/cifar10, uoft-cs/cifar100) and extract frozen
ResNet-18 features (timm resnet18.a1_in1k, inputs resized to 96 px, 512-d, float16) into ./.cache/cifar/.
Exported from analysis_notebook.ipynb; only the cache path default was changed."""
import os, io, time, json, numpy as np, torch, timm
from huggingface_hub import hf_hub_download, list_repo_files
import pyarrow.parquet as pq
from PIL import Image
torch.set_num_threads(2)
C = os.path.join(os.environ.get("CS_WORKDIR", "."), ".cache", "cifar"); os.makedirs(C, exist_ok=True)

def load_hf(repo):
    files = [f for f in list_repo_files(repo, repo_type="dataset") if f.endswith(".parquet")]
    print(repo, files, flush=True)
    out = {}
    for split in ("train", "test"):
        tabs = [pq.read_table(hf_hub_download(repo, f, repo_type="dataset")) for f in files if f"/{split}" in f or f.split("/")[-1].startswith(split)]
        t = __import__("pyarrow").concat_tables(tabs)
        cols = t.column_names; print(split, cols, t.num_rows, flush=True)
        imgcol = [c for c in cols if "im" in c.lower()][0]
        labcol = "fine_label" if "fine_label" in cols else [c for c in cols if "label" in c.lower()][0]
        imgs = np.stack([np.array(Image.open(io.BytesIO(d["bytes"])).convert("RGB")) for d in t.column(imgcol).to_pylist()])
        out[split] = (imgs, np.array(t.column(labcol).to_pylist(), dtype=np.int64))
    return out

model = timm.create_model("resnet18.a1_in1k", pretrained=True, num_classes=0).eval()
cfg = model.pretrained_cfg; mean = torch.tensor(cfg["mean"]).view(1,3,1,1); std = torch.tensor(cfg["std"]).view(1,3,1,1)
print("model ok", cfg.get("hf_hub_id"), flush=True)

@torch.no_grad()
def feats(x, res=96, bs=256):
    out = []
    for i in range(0, len(x), bs):
        b = torch.from_numpy(x[i:i+bs]).permute(0,3,1,2).float()/255.
        b = torch.nn.functional.interpolate(b, size=res, mode="bilinear", align_corners=False)
        out.append(model((b-mean)/std).numpy().astype(np.float16))
    return np.concatenate(out)

for name, repo in (("cifar10", "uoft-cs/cifar10"), ("cifar100", "uoft-cs/cifar100")):
    d = load_hf(repo)
    for split, (x, y) in d.items():
        np.save(f"{C}/{name}_{split}_y.npy", y)
        if name == "cifar10": np.save(f"{C}/{name}_{split}_x_uint8.npy", x)
        t0 = time.time(); f = feats(x); np.save(f"{C}/{name}_{split}_feat_r18.npy", f)
        print(name, split, x.shape, f.shape, f"{time.time()-t0:.0f}s", flush=True)
json.dump({"model": "timm resnet18.a1_in1k (Hugging Face)", "input_res": 96, "feature_dim": 512}, open(f"{C}/meta.json","w"))
print("done")
