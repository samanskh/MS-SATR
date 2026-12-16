"""Run experiment 01, the matched four-condition MiniImageNet ablation."""
import argparse
import os
from pathlib import Path

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--check", action="store_true", help="Check data, weights, CUDA and one image batch.")
parser.add_argument("--api-test", action="store_true", help="Generate and cache one class to verify the API.")
parser.add_argument("--feature-batch", type=int, default=128)
parser.add_argument("--prepare-prompts", action="store_true", help="Validate or complete the prompt cache and exit.")
parser.add_argument("--generate-prompts", action="store_true", help="Allow API calls for missing classes.")
parser.add_argument("--plot-figure4", action="store_true", help="Plot a fixed Stage 3 MiniImageNet test episode and exit.")
args = parser.parse_args()
if args.plot_figure4 and (args.generate_prompts or args.api_test or args.check or args.prepare_prompts):
    parser.error("--plot-figure4 runs independently and requires the completed prompt cache.")
ROOT = Path(os.environ.get("SATR_PROJECT", Path(__file__).resolve().parent)).resolve()


# ============================ CONFIG ============================
DATASET = "miniimagenet"

DATA_ROOT = ROOT / "data" / "miniimagenet"
CHECKPOINT_ROOT = ROOT / "weights"
AUTO_DOWNLOAD_OFFICIAL_WEIGHTS = False

SHOTS_TO_RUN = [1, 5]
WAY, QUERY = 5, 15
FAST_RUN = False
SEEDS = [0] if FAST_RUN else [0, 1, 2]

WORK_DIR = ROOT / "results" / "01_miniimagenet_ablation"
FEATURE_BATCH_SIZE = args.feature_batch
HEAD_HIDDEN, HEAD_EMBED = 640, 256
HEAD_EPOCHS = 3 if FAST_RUN else 40
HEAD_BATCH, HEAD_LR, HEAD_WD = 256, 1e-3, 1e-2
MAPPER_STEPS = 40 if FAST_RUN else 400
MAPPER_BATCH, MAPPER_LR, MAPPER_WD = 1024, 2e-3, 1e-2
TEXT_NOISE, MSE_WEIGHT, VALIDATE_EVERY = 0.2, 1.0, 20
LAMBDA_GRID = [i / 20 for i in range(21)]
N_VAL_EPISODES = 100 if FAST_RUN else 500
N_TEST_EPISODES = 500 if FAST_RUN else 10000
SELECT_VAL_EPISODES = 100 if FAST_RUN else 300
EPISODE_BATCH_SIZE = 100
TEMPERATURE_GRID = [0.01, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100, 300, 1000]
FUSION_STEPS, FUSION_LR = (80 if FAST_RUN else 300), 0.05

# Semantic-Anchored Transductive Refinement (validation-selected; test labels are never used).
REFINE_STEPS = 3 if FAST_RUN else 6
REFINE_SINKHORN_STEPS = 6
REFINE_RHO_GRID = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
REFINE_SOFTNESS_GRID = [0.5, 1.0, 2.0]
CLIP_MODEL = "openai/clip-vit-base-patch32"

# OpenAI: one inexpensive current model only. No automatic expensive fallback.
LLM_MODEL = "gpt-6-luna"
GENERATE_LLM_PROMPTS = args.generate_prompts
LLM_BATCH_SIZE = 10              # 100 classes -> normally 10 requests
LLM_MAX_API_CALLS = 16           # hard per-run safety cap, including failed attempts
LLM_MAX_RETRIES = 2
LLM_MAX_OUTPUT_TOKENS = 1800

# Published GPT-6 Luna standard text rates, USD per 1M tokens; used only for local estimates.
LLM_INPUT_USD_PER_M = 0.10
LLM_OUTPUT_USD_PER_M = 0.50

# ============================ SETUP ============================
import os, sys, math, time, random, pickle, hashlib, subprocess
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

assert DATASET in {"miniimagenet", "tieredimagenet", "cifar_fs", "fc100"}
assert set(SHOTS_TO_RUN).issubset({1, 5})
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if device.type != "cuda": raise SystemExit("CUDA is unavailable. Check nvidia-smi and your PyTorch installation.")
WORK = Path(WORK_DIR); WORK.mkdir(parents=True, exist_ok=True)
SEMFew_ROOT = ROOT / "SemFew"

def sh(args):
    p = subprocess.run(args, text=True, capture_output=True)
    if p.returncode:
        print(p.stdout[-2000:]); print(p.stderr[-2000:]); raise RuntimeError(args)
    return p.stdout

if not (SEMFew_ROOT / "model").exists():
    sh(["git", "clone", "-q", "--depth", "1", "https://github.com/zhangdoudou123/SemFew.git", str(SEMFew_ROOT)])
sys.path.insert(0, str(SEMFew_ROOT))

SPECS = {
    "miniimagenet":   {"classes": (64, 16, 20)},
    "tieredimagenet": {"classes": (351, 97, 160)},
    "cifar_fs":       {"classes": (64, 16, 20)},
    "fc100":          {"classes": (60, 20, 20)},
}
# Official encoder files from the SemFew CVPR 2024 checkpoint folder.
OFFICIAL_WEIGHTS = {
    "miniimagenet":   ("ResNet-MiniImageNet.pth",   "1mqUugCI_XaNSLzJMwH52X0SpufBwUZEF", "9c4e7ce3e33274ee02127c06f4937a0b0148cfd049c6f487706420fb18a33556"),
    "tieredimagenet": ("ResNet-TieredImageNet.pth", "1uY9-PvWbe05KAAP1-IVHnI-unfAVIojd", "a0c11333068e4db90fb454db43733263b9db49395c641ac49de7b36ca59c2db7"),
    "cifar_fs":       ("ResNet-CIFAR-FS.pth",       "1P8-ndMKGVunNFmq_FVW-mRpbs0xs9H2F", "4cec7c6102b7c82967f4d8ae5578ba9ba35c9e4941c77335b7f65e78ba26950c"),
    "fc100":          ("ResNet-FC100.pth",          "1uF06cPlmUoJlGkXLBPEKq7TyxEBgEe5j", "241a5e8605fbf248f85292e5d76289065e4c1dd889e43eccd303e9d59c782fd8"),
}
print("Device:", device, "| dataset:", DATASET, "| expected classes:", SPECS[DATASET]["classes"])
cv_threads = int(os.environ.get("TIERED_CPU_THREADS", "4"))
torch.set_num_threads(cv_threads)

def get_openai_client():
    from openai import OpenAI
    if not os.environ.get("OPENAI_API_KEY"):
        raise RuntimeError("Set OPENAI_API_KEY in this shell if the prompt cache is incomplete.")
    return OpenAI(timeout=60.0, max_retries=0)

def estimated_usd(prompt_tokens, completion_tokens):
    return prompt_tokens * LLM_INPUT_USD_PER_M / 1_000_000 + completion_tokens * LLM_OUTPUT_USD_PER_M / 1_000_000



# ============================ DATA LOADERS ============================
IMAGENET_MEAN = np.array([120.39586422, 115.59361427, 104.54012653]) / 255.0
IMAGENET_STD  = np.array([70.68188272, 68.27635443, 72.54505529]) / 255.0
if DATASET in {"cifar_fs", "fc100"}:
    EVAL_TF = transforms.Compose([transforms.ToTensor(), transforms.Normalize((0.4914,0.4822,0.4465),(0.2023,0.1994,0.2010))])
else:
    EVAL_TF = transforms.Compose([transforms.Resize(84), transforms.CenterCrop(84), transforms.ToTensor(),
                                  transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)])

class BenchDataset(Dataset):
    def __init__(self, data, labels, names):
        self.data = data
        raw = list(labels)
        order = list(dict.fromkeys(raw))
        self.raw_classes = order
        lut = {v:i for i,v in enumerate(order)}
        self.labels = torch.tensor([lut[x] for x in raw], dtype=torch.long)
        self.class_names = [names[x] for x in order]
    def __len__(self): return len(self.labels)
    def __getitem__(self, i):
        x = self.data[i]
        if isinstance(x, (str, Path)):
            im = Image.open(x).convert("RGB")
        elif isinstance(x, (bytes, bytearray)) or (isinstance(x, np.ndarray) and x.ndim == 1):
            import cv2
            buf = np.frombuffer(x, dtype=np.uint8) if isinstance(x, (bytes, bytearray)) else x
            arr = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
            im = Image.fromarray(arr).convert("RGB")
        else:
            im = Image.fromarray(np.asarray(x).astype(np.uint8)).convert("RGB")
        return EVAL_TF(im), self.labels[i]

def load_pickle(path):
    with open(path, "rb") as f:
        try: return pickle.load(f)
        except UnicodeDecodeError:
            f.seek(0); return pickle.load(f, encoding="latin1")

def find_dir_with(root, filename):
    root = Path(root)
    hits = list(root.rglob(filename)) if root.exists() else []
    if len(hits) != 1:
        raise FileNotFoundError(f"Expected exactly one {filename} under {root}; found {hits}")
    return hits[0].parent

def find_imagefolder_root(root):
    root=Path(root); candidates=[root]+[p.parent for p in root.rglob("train") if p.is_dir()]
    good=[]
    for p in candidates:
        if all((p/s).is_dir() for s in ["train","val","test"]): good.append(p)
    good=list(dict.fromkeys(good))
    if len(good)!=1: raise FileNotFoundError(f"Expected one root containing train/ val/ test/ under {root}; found {good}")
    return good[0]

def find_csv_split_root(root):
    root=Path(root); candidates=[]
    if root.exists():
        candidates=[p.parent for p in root.rglob("train.csv")]
    good=[]
    for p in candidates:
        if (p/"val.csv").is_file() and (p/"test.csv").is_file() and (p/"images").is_dir(): good.append(p)
    good=list(dict.fromkeys(good))
    if len(good)!=1:
        raise FileNotFoundError(f"Expected one root containing images/ and train.csv/val.csv/test.csv under {root}; found {good}")
    return good[0]

def semantic_name(name):
    return name.replace("_"," ").replace("-"," ").strip()

def imagenet_wnid_names():
    import json, urllib.request
    cache=WORK/"imagenet_class_index.json"
    if not cache.exists():
        urllib.request.urlretrieve("https://s3.amazonaws.com/deep-learning-models/image-models/imagenet_class_index.json",cache)
    return {v[0]:v[1].replace("_"," ") for v in json.loads(cache.read_text()).values()}

def imagefolder_name(folder, wnid_name):
    # Kaggle's tieredImageNet mirror uses ImageNet WordNet IDs as class folders.
    # Also handle folders such as n01440764_tench while retaining descriptive names.
    import re
    match=re.match(r"^(n[0-9]{8})(?:[_-].*)?$",folder)
    if match:
        wnid=match.group(1)
        if wnid not in wnid_name:
            raise ValueError(f"Unknown ImageNet WordNet class folder: {folder}")
        return wnid_name[wnid]
    name=semantic_name(folder)
    if name.isdigit():
        raise ValueError("Numeric class folders cannot supply semantic CLIP prompts; use WordNet-ID or descriptive class folders.")
    return name

def load_imagefolder_splits(base):
    from torchvision.datasets import ImageFolder
    wnid_name=imagenet_wnid_names() if DATASET in {"miniimagenet","tieredimagenet"} else {}
    out={}
    for split in ["train","val","test"]:
        ds=ImageFolder(base/split)
        names={i:imagefolder_name(folder,wnid_name) for i,folder in enumerate(ds.classes)}
        out[split]=BenchDataset([p for p,_ in ds.samples],ds.targets,names)
    print(f"Dataset format: ImageFolder at {base}")
    return out

def load_csv_splits(base):
    wnid_name=imagenet_wnid_names()
    out={}
    for split in ["train","val","test"]:
        frame=pd.read_csv(base/f"{split}.csv")
        columns={str(c).strip().lower():c for c in frame.columns}
        file_col=next((columns[k] for k in ["filename","file","image","image_name","path"] if k in columns),None)
        label_col=next((columns[k] for k in ["label","class","class_name","wnid"] if k in columns),None)
        if file_col is None or label_col is None:
            raise ValueError(f"{split}.csv must contain filename and label columns; found {list(frame.columns)}")
        files=[]
        for value in frame[file_col].astype(str):
            candidate=base/value
            if not candidate.is_file(): candidate=base/"images"/Path(value).name
            if not candidate.is_file(): raise FileNotFoundError(f"{split}.csv references a missing image: {value}")
            files.append(candidate)
        labels=frame[label_col].astype(str).tolist()
        unique=list(dict.fromkeys(labels))
        names={label:imagefolder_name(label,wnid_name) for label in unique}
        out[split]=BenchDataset(files,labels,names)
    print(f"Dataset format: miniImageNet CSV splits at {base}")
    return out

base = find_csv_split_root(DATA_ROOT)
DATASETS = load_csv_splits(base)
split_spec = {"train": (38400, 64), "val": (9600, 16), "test": (12000, 20)}
index_digest = hashlib.sha256()
seen_classes = set()
for split, (n_images, n_classes) in split_spec.items():
    ds = DATASETS[split]
    if len(ds) != n_images or len(ds.class_names) != n_classes:
        raise ValueError(f"{split}: expected {n_images} images / {n_classes} classes, "
                         f"found {len(ds)} / {len(ds.class_names)}.")
    if len(set(ds.data)) != n_images or len(set(ds.class_names)) != n_classes:
        raise ValueError(f"{split}: duplicate image paths or class names.")
    if seen_classes.intersection(ds.raw_classes) or torch.bincount(ds.labels).min() != 600:
        raise ValueError(f"{split}: classes must be disjoint across splits with 600 images per class.")
    seen_classes.update(ds.raw_classes)
    index_digest.update((base / f"{split}.csv").read_bytes())
    print(f"{split}: {len(ds):,} images / {n_classes} classes.")
DATA_INDEX_HASH = index_digest.hexdigest()[:12]
print("MiniImageNet split CSV fingerprint:", DATA_INDEX_HASH)
LABELS = {s: d.labels for s, d in DATASETS.items()}
CLASS_NAMES = {s: d.class_names for s, d in DATASETS.items()}
CLASS_INDICES = {s: [(d.labels == c).nonzero(as_tuple=True)[0]
                     for c in range(len(d.class_names))] for s, d in DATASETS.items()}


# ============================ CHECKPOINTS + ENCODER ============================
from model.res12 import ResNet

def resolve_checkpoint():
    filename,gid,expected_sha=OFFICIAL_WEIGHTS[DATASET]
    if CHECKPOINT_ROOT:
        hits=list(Path(CHECKPOINT_ROOT).rglob(filename))
        if len(hits)!=1: raise FileNotFoundError(f"Expected exactly one {filename} under {CHECKPOINT_ROOT}; found {hits}")
        out=hits[0]
        assert hashlib.sha256(out.read_bytes()).hexdigest()==expected_sha, f"SHA-256 mismatch for {out}"
        return out
    if not AUTO_DOWNLOAD_OFFICIAL_WEIGHTS:
        raise RuntimeError(f"Attach {filename} as a Kaggle Input and set CHECKPOINT_ROOT")
    out=WORK/filename
    if not out.exists(): sh([sys.executable,"-m","gdown","--id",gid,"-O",str(out)])
    assert hashlib.sha256(out.read_bytes()).hexdigest()==expected_sha, f"SHA-256 mismatch for {out}"
    return out

def load_encoder():
    path=resolve_checkpoint(); provenance="official SemFew CVPR 2024"
    try: obj = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError: obj = torch.load(path, map_location="cpu")
    state = obj.get("params", obj.get("state_dict", obj))
    state = {k.removeprefix("module."):v for k,v in state.items()}
    enc_state = {k.removeprefix("encoder."):v for k,v in state.items() if k.startswith("encoder.")}
    if not enc_state:
        probe = ResNet().state_dict()
        enc_state = {k:v for k,v in state.items() if k in probe and probe[k].shape == v.shape}
    enc = ResNet(avg_pool=False, drop_block=DATASET in {"miniimagenet","tieredimagenet"})
    result = enc.load_state_dict(enc_state, strict=True)
    enc = enc.to(device).eval()
    for p in enc.parameters(): p.requires_grad_(False)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
    print(f"{DATASET}: {provenance} | {path.name} | sha256[:12]={sha} | {result}")
    return enc, path, provenance, sha

# ============================ FEATURES + EPISODES ============================
STAGES = ["stage1","stage2","stage3","stage4"]

def extract_features(encoder, ckpt_sha):
    tag = f"{DATASET}_{ckpt_sha}_{DATA_INDEX_HASH}"
    all_gap = {}
    for split, ds in DATASETS.items():
        cache = WORK/f"gap_{tag}_{split}.pt"
        if cache.exists():
            print(f"Loading cached {split} features", flush=True)
            saved = torch.load(cache, map_location="cpu", weights_only=False)
            if torch.equal(saved["labels"], LABELS[split]):
                all_gap[split] = saved["gap"]; continue
        print(f"Extracting {split} features from {len(ds):,} images", flush=True)
        store, parts = {}, {s:[] for s in STAGES}
        hooks=[]
        for s in STAGES:
            def hook(_m,_i,o,name=s): store[name]=o.float().mean((-2,-1))
            hooks.append(getattr(encoder,s.replace("stage","layer")).register_forward_hook(hook))
        try:
            batches = DataLoader(ds, batch_size=FEATURE_BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=True)
            for i, (x, _) in enumerate(batches, 1):
                store.clear(); encoder(x.to(device,non_blocking=True))
                for s in STAGES: parts[s].append(store[s].cpu())
                if i == 1 or i % 200 == 0:
                    print(f"{split}: batch {i}/{len(batches)}", flush=True)
        finally:
            for h in hooks: h.remove()
        gap = {s: torch.cat(parts[s]) for s in STAGES}
        pending = cache.with_suffix(".tmp")
        torch.save({"gap": gap, "labels": LABELS[split]}, pending)
        pending.replace(cache)
        all_gap[split]=gap
    return all_gap

def sample_episodes(split, shot, n, seed):
    tables=CLASS_INDICES[split]; g=torch.Generator().manual_seed(seed)
    chosen=torch.stack([torch.randperm(len(tables),generator=g)[:WAY] for _ in range(n)])
    sup=torch.empty(n,WAY,shot,dtype=torch.long); qry=torch.empty(n,WAY,QUERY,dtype=torch.long)
    for e in range(n):
        for w,c in enumerate(chosen[e].tolist()):
            p=tables[c][torch.randperm(len(tables[c]),generator=g)[:shot+QUERY]]
            sup[e,w],qry[e,w]=p[:shot],p[shot:]
    return chosen,sup,qry

TARGET=torch.arange(WAY,device=device).repeat_interleave(QUERY)
def make_eps(shot):
    return {("val",shot):sample_episodes("val",shot,N_VAL_EPISODES,17000+shot),
            ("test",shot):sample_episodes("test",shot,N_TEST_EPISODES,27000+shot),
            ("select",shot):sample_episodes("val",shot,SELECT_VAL_EPISODES,37000+shot)}

def logits(bank,split,stage,sup,qry,temp,mapped=None,cls=None,lam=0):
    # Feature banks and episode indices stay on CPU so tieredImageNet fits in memory.
    f=bank[split][stage]; proto=f[sup].mean(2).to(device)
    if mapped is not None and lam>0: proto=(1-lam)*proto+lam*mapped[cls.to(device)]
    q=f[qry].reshape(len(sup),WAY*QUERY,-1).to(device)
    return -torch.cdist(q,proto).square()/float(temp)

@torch.no_grad()
def episode_acc(bank,split,shot,stage,temp,eps,key=None):
    cls,sup,qry=eps[(key or split,shot)]; out=[]
    for a in range(0,len(cls),EPISODE_BATCH_SIZE):
        z=logits(bank, "val" if key=="select" else split, stage, sup[a:a+EPISODE_BATCH_SIZE],qry[a:a+EPISODE_BATCH_SIZE],temp)
        out.append((z.argmax(-1)==TARGET).float().mean(-1).cpu())
    return torch.cat(out)

def tune_temp(bank,shot,stage,eps,key="val"):
    cls,sup,qry=eps[(key,shot)]; best=(1e99,None)
    with torch.no_grad():
        for t in TEMPERATURE_GRID:
            losses=[]
            for a in range(0,len(cls),EPISODE_BATCH_SIZE):
                z=logits(bank,"val",stage,sup[a:a+EPISODE_BATCH_SIZE],qry[a:a+EPISODE_BATCH_SIZE],t)
                losses.append(F.cross_entropy(z.reshape(-1,WAY),TARGET.repeat(min(EPISODE_BATCH_SIZE,len(cls)-a))))
            v=torch.stack(losses).mean().item()
            if v<best[0]: best=(v,float(t))
    return best[1]

# ============================ HYBRID HEADS ============================
class StageHead(nn.Module):
    def __init__(self,d):
        super().__init__(); self.net=nn.Sequential(nn.Linear(d,HEAD_HIDDEN),nn.BatchNorm1d(HEAD_HIDDEN),nn.ReLU(),nn.Linear(HEAD_HIDDEN,HEAD_EMBED))
    def forward(self,x): return F.normalize(self.net(x),dim=-1)
class CosineClassifier(nn.Module):
    def __init__(self,n):
        super().__init__(); self.weight=nn.Parameter(torch.randn(n,HEAD_EMBED)*.02); self.scale=nn.Parameter(torch.tensor(math.log(10.)))
    def forward(self,x): return self.scale.exp().clamp(max=100)*F.linear(x,F.normalize(self.weight,dim=-1))
@torch.no_grad()
def apply_head(h,x,bs=8192): return torch.cat([h(x[i:i+bs].to(device)).cpu() for i in range(0,len(x),bs)])

def train_heads(gap,shot,eps,seed,stages=None):
    heads={}
    y=LABELS["train"]; nclass=len(CLASS_NAMES["train"])
    for si,st in enumerate(STAGES[:3]):
        if stages is not None and st not in stages:
            continue
        torch.manual_seed(seed*100+si); h=StageHead(gap["train"][st].shape[1]).to(device); c=CosineClassifier(nclass).to(device)
        opt=torch.optim.AdamW(list(h.parameters())+list(c.parameters()),lr=HEAD_LR,weight_decay=HEAD_WD)
        best=(-1,None)
        for ep in range(HEAD_EPOCHS):
            h.train(); perm=torch.randperm(len(y))
            for a in range(0,len(y),HEAD_BATCH):
                ix=perm[a:a+HEAD_BATCH]
                if len(ix)<2: continue
                loss=F.cross_entropy(c(h(gap["train"][st][ix].to(device))),y[ix].to(device)); opt.zero_grad(); loss.backward(); opt.step()
            h.eval(); val={"val":{st:apply_head(h,gap["val"][st])}}
            t=tune_temp(val,shot,st,eps,"select")
            score=episode_acc(val,"val",shot,st,t,eps,"select").mean().item()
            if score>best[0]: best=(score,{k:v.detach().cpu().clone() for k,v in h.state_dict().items()})
        h.load_state_dict(best[1]); h.eval(); heads[st]=h
        print(f"  seed={seed} {st} selected val={best[0]*100:.2f}")
    return heads

def hybrid_bank(gap,heads):
    return {sp:{st:(apply_head(heads[st],gap[sp][st]) if st in heads else gap[sp][st]) for st in STAGES} for sp in gap}

encoder, path, provenance, sha = load_encoder()
if args.check:
    d = DATASETS["val"]
    x = torch.stack([d[i][0] for i in range(4)]).to(device)
    with torch.inference_mode():
        encoder(x)
    print("Preflight passed:", torch.cuda.get_device_name(), x.shape)
    raise SystemExit(0)


# ============================ CLIP + LLM PROMPTS ============================
import json, time
from transformers import CLIPTokenizer, CLIPTextModelWithProjection

# ---------- fixed LLM descriptions: generate once, cache, and validate ----------
LLM_CACHE = WORK / "llm_stage_prompts.json"
STAGE_KEYS = ["stage1", "stage2", "stage3", "stage4"]
ALL_NAMES = sorted({name for names in CLASS_NAMES.values() for name in names})
LLM_USAGE = {"calls": 0, "input_tokens": 0, "output_tokens": 0}

def valid_prompt_entry(name, entry):
    return isinstance(entry, dict) and all(
        isinstance(entry.get(s), str) and len(entry[s].split()) >= 3 and name.lower() in entry[s].lower()
        for s in STAGE_KEYS
    )

def prompt_schema(names):
    stage_obj = {
        "type": "object",
        "properties": {s: {"type": "string"} for s in STAGE_KEYS},
        "required": STAGE_KEYS,
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {n: stage_obj for n in names},
        "required": names,
        "additionalProperties": False,
    }

def prompt_messages(names):
    return [
        {"role": "system", "content": "You write concise, visually grounded descriptions for an image-text classifier."},
        {"role": "user", "content": (
            "For every class, write four distinct image descriptions. Each must be one sentence, at most 18 words, "
            "contain the class name exactly, and mention only visible properties. "
            "stage1: dominant colors and textures. stage2: edges, outline, and basic shapes. "
            "stage3: distinctive parts and spatial structure. stage4: whole object and typical visual context. "
            "Avoid nonvisual facts and avoid saying stage1/stage2/stage3/stage4. Classes: " + json.dumps(names)
        )},
    ]

def call_prompt_batch(client, names):
    last = None
    for attempt in range(LLM_MAX_RETRIES + 1):
        if LLM_USAGE["calls"] >= LLM_MAX_API_CALLS:
            raise RuntimeError(f"Hard API call cap reached ({LLM_MAX_API_CALLS}). Cached results are safe; rerun to continue.")
        LLM_USAGE["calls"] += 1
        try:
            response = client.chat.completions.create(
                model=LLM_MODEL,
                messages=prompt_messages(names),
                reasoning_effort="none",
                max_completion_tokens=LLM_MAX_OUTPUT_TOKENS,
                response_format={"type": "json_schema", "json_schema": {
                    "name": "miniimagenet_stage_prompts", "strict": True, "schema": prompt_schema(names)
                }},
            )
            if response.usage:
                LLM_USAGE["input_tokens"] += response.usage.prompt_tokens
                LLM_USAGE["output_tokens"] += response.usage.completion_tokens
            return json.loads(response.choices[0].message.content)
        except Exception as e:
            last = e
            msg = str(e).lower()
            if any(x in msg for x in ["invalid_api_key", "incorrect api key", "credit_balance_exhausted", "insufficient_quota", "billing"]):
                raise RuntimeError(f"OpenAI authentication/billing error: {e}") from e
            if attempt < LLM_MAX_RETRIES:
                time.sleep(2 ** (attempt + 1))
    raise RuntimeError(f"LLM batch failed after retries: {last}") from last

def load_or_generate_prompts(test_only=False):
    entries = {}
    if LLM_CACHE.exists():
        saved = json.loads(LLM_CACHE.read_text(encoding="utf-8"))
        if saved.get("model") == LLM_MODEL and saved.get("prompt_version") == 2:
            entries = {n: e for n, e in saved.get("entries", {}).items() if valid_prompt_entry(n, e)}
            print(f"Loaded {len(entries)}/{len(ALL_NAMES)} cached class descriptions")
    if not GENERATE_LLM_PROMPTS and len(entries) != len(ALL_NAMES):
        raise RuntimeError(f"Prompt cache incomplete ({len(entries)}/{len(ALL_NAMES)}) at {LLM_CACHE}. Copy the original cache or pass --generate-prompts.")
    client = None
    missing = [n for n in ALL_NAMES if n not in entries]
    if test_only:
        missing = missing[:1]
    for a in range(0, len(missing), LLM_BATCH_SIZE):
        names = missing[a:a+LLM_BATCH_SIZE]
        if client is None: client = get_openai_client()
        batch = call_prompt_batch(client, names)
        for name in names:
            entry = batch.get(name)
            if isinstance(entry, dict):
                for stage in STAGE_KEYS:
                    value = entry.get(stage)
                    if isinstance(value, str) and len(value.split()) >= 3 and name.lower() not in value.lower():
                        entry[stage] = f"{name}: {value}"
        bad = [n for n in names if not valid_prompt_entry(n, batch.get(n))]
        if bad:
            raise ValueError(f"Invalid structured descriptions for {bad}; cached earlier batches remain safe.")
        entries.update({n: batch[n] for n in names})
        pending = LLM_CACHE.with_suffix(".tmp")
        pending.write_text(json.dumps({
            "model": LLM_MODEL, "prompt_version": 2, "entries": entries
        }, indent=2, ensure_ascii=False), encoding="utf-8")
        pending.replace(LLM_CACHE)
        print(f"LLM prompts cached: {len(entries)}/{len(ALL_NAMES)} classes")
    if test_only:
        print("API and structured response verified." if missing else "Cache complete. Skipped the API request.")
        return entries
    if set(entries) != set(ALL_NAMES):
        raise RuntimeError("The LLM prompt set is incomplete; refusing to mix in fallback prompts.")
    cost = estimated_usd(LLM_USAGE["input_tokens"], LLM_USAGE["output_tokens"])
    print(f"OpenAI this run: {LLM_USAGE['calls']} calls, {LLM_USAGE['input_tokens']} input tokens, "
          f"{LLM_USAGE['output_tokens']} output tokens, estimated ${cost:.4f}")
    return entries

if args.api_test:
    load_or_generate_prompts(test_only=True)
    raise SystemExit(0)
LLM_PROMPTS = load_or_generate_prompts()
PROMPT_HASH = hashlib.sha256(json.dumps(LLM_PROMPTS, sort_keys=True).encode()).hexdigest()[:12]
print(f"Verified {len(LLM_PROMPTS)} cached MiniImageNet class descriptions ({PROMPT_HASH}).")
if args.prepare_prompts:
    raise SystemExit(0)
if not args.plot_figure4:
    pd.DataFrame([
        {"class": n, **LLM_PROMPTS[n]} for n in ALL_NAMES
    ]).to_csv(WORK / "llm_stage_prompts.csv", index=False)

tok = CLIPTokenizer.from_pretrained(CLIP_MODEL)
clip = CLIPTextModelWithProjection.from_pretrained(CLIP_MODEL).to(device).eval()
for p in clip.parameters(): p.requires_grad_(False)
Dt = clip.config.projection_dim

def encode_ids(ids, mask):
    o = clip.text_model(input_ids=ids, attention_mask=mask)
    return F.normalize(clip.text_projection(o.pooler_output).float(), dim=-1)

@torch.no_grad()
def encode_text(strings, batch_size=128):
    parts = []
    for a in range(0, len(strings), batch_size):
        b = tok(strings[a:a+batch_size], padding=True, truncation=True, max_length=77, return_tensors="pt")
        parts.append(encode_ids(b.input_ids.to(device), b.attention_mask.to(device)))
    return torch.cat(parts)

# Encode fixed LLM text; center/scale using base (train) classes only, per stage.
LLM_TEXT = {s: {} for s in STAGE_KEYS}
for s in STAGE_KEYS:
    raw = {sp: encode_text([LLM_PROMPTS[n][s] for n in CLASS_NAMES[sp]]) for sp in ["train", "val", "test"]}
    mu = raw["train"].mean(0, keepdim=True)
    scale = float(1 / (raw["train"] - mu).norm(dim=1).mean().clamp_min(1e-8))
    LLM_TEXT[s] = {sp: (raw[sp] - mu) * scale for sp in raw}

def class_means(x, y, n): return torch.stack([x[y == c].mean(0) for c in range(n)])

def make_mapper(d, means, seed):
    torch.manual_seed(seed)
    g = nn.Sequential(nn.Dropout(.1), nn.Linear(Dt, 1024), nn.GELU(), nn.Dropout(.3), nn.Linear(1024, d)).to(device)
    nn.init.normal_(g[-1].weight, std=1e-3)
    with torch.no_grad(): g[-1].bias.copy_(means.mean(0))
    return g

def _mapper_setup(bank, stage, seed):
    x = bank["train"][stage]; y = LABELS["train"]
    means_cpu = class_means(x, y, len(CLASS_NAMES["train"])); means = means_cpu.to(device)
    ss = 0.; n_seen = 0
    for a in range(0, len(x), 8192):
        xb = x[a:a+8192]; yb = y[a:a+8192]
        ss += (xb-means_cpu[yb]).pow(2).sum().item(); n_seen += len(xb)
    temp = max(ss/n_seen, 1e-4)
    return x, y, means, temp, make_mapper(x.shape[1], means, seed)

@torch.no_grad()
def mapper_score(g, bank, stage, text_val):
    g.eval(); mapped = g(text_val); correct = 0
    xv = bank["val"][stage]; yv = LABELS["val"]
    for a in range(0, len(xv), 8192):
        pred = torch.cdist(xv[a:a+8192].to(device), mapped).argmin(1).cpu()
        correct += (pred == yv[a:a+8192]).sum().item()
    return correct / len(xv)

def train_fixed_mapper(bank, stage, seed, text_bank):
    x, y, means, temp, g = _mapper_setup(bank, stage, seed)
    opt = torch.optim.AdamW(g.parameters(), lr=MAPPER_LR, weight_decay=MAPPER_WD)
    best = (mapper_score(g, bank, stage, text_bank["val"]), {k:v.detach().cpu().clone() for k,v in g.state_dict().items()})
    for step in range(1, MAPPER_STEPS+1):
        g.train(); tt = text_bank["train"]
        mapped = g(tt + TEXT_NOISE*torch.randn_like(tt)/math.sqrt(Dt))
        ix = torch.randint(len(x), (min(MAPPER_BATCH, len(x)),))
        loss = F.cross_entropy(-torch.cdist(x[ix].to(device), mapped).square()/temp, y[ix].to(device)) + MSE_WEIGHT*F.mse_loss(mapped, means)
        opt.zero_grad(); loss.backward(); opt.step()
        if step % VALIDATE_EVERY == 0 or step == MAPPER_STEPS:
            sc = mapper_score(g, bank, stage, text_bank["val"])
            if sc > best[0]: best = (sc, {k:v.detach().cpu().clone() for k,v in g.state_dict().items()})
    g.load_state_dict(best[1]); g.eval()
    return g, text_bank, best[0]*100


# ============================ CALIBRATION, FUSION, SATR ============================
def stage_logs(bank, split, shot, eps, temps, mapped=None, lams=None):
    cls, sup, qry = eps[(split, shot)]; outs = []
    with torch.no_grad():
        for st in STAGES:
            parts = []
            for a in range(0, len(cls), EPISODE_BATCH_SIZE):
                sl = slice(a, a + EPISODE_BATCH_SIZE)
                z = logits(bank, split, st, sup[sl], qry[sl], temps[st],
                           None if mapped is None else mapped[st], cls[sl],
                           0 if lams is None else lams[st])
                parts.append(F.log_softmax(z, -1))
            outs.append(torch.cat(parts))
    return torch.stack(outs)


def select_lambda(bank, shot, eps, stage, temp, mapped):
    cls, sup, qry = eps[("val", shot)]; best = (-1, 0.)
    with torch.no_grad():
        for lam in LAMBDA_GRID:
            scores = []
            for a in range(0, len(cls), EPISODE_BATCH_SIZE):
                sl = slice(a, a + EPISODE_BATCH_SIZE)
                z = logits(bank, "val", stage, sup[sl], qry[sl], temp, mapped, cls[sl], lam)
                scores.append((z.argmax(-1) == TARGET).float().mean(-1))
            sc = torch.cat(scores).mean().item()
            if sc > best[0]: best = (sc, float(lam))
    return best[1]


def balanced_assign(score, softness):
    """Soft assignments with equal expected query mass per class (standard balanced episodes)."""
    logp = score / float(softness)
    target_mass = score.shape[1] / score.shape[2]
    for _ in range(REFINE_SINKHORN_STEPS):
        logp = logp - torch.logsumexp(logp, dim=-1, keepdim=True)
        logp = logp + math.log(target_mass) - torch.logsumexp(logp, dim=-2, keepdim=True)
    return F.softmax(logp, dim=-1)


def refined_episode(bank, split, stage, sup, qry, temp, mapped, cls, lam, rho, softness):
    """Refine a support+semantic anchor with unlabeled query structure, without using query labels."""
    f = bank[split][stage]
    visual = f[sup].mean(2).to(device)
    anchor = visual
    if mapped is not None and lam > 0:
        anchor = (1 - lam) * visual + lam * mapped[cls.to(device)]
    q = f[qry].reshape(len(sup), WAY * QUERY, -1).to(device)
    proto = anchor
    for _ in range(REFINE_STEPS):
        score = -torch.cdist(q, proto).square() / float(temp)
        prob = balanced_assign(score, softness)
        qmean = torch.einsum("bqc,bqd->bcd", prob, q) / prob.sum(1).unsqueeze(-1).clamp_min(1e-8)
        proto = (1 - rho) * anchor + rho * qmean
    return q, anchor, proto


def refined_logits(bank, split, stage, sup, qry, temp, mapped, cls, lam, rho, softness):
    query, _, prototype = refined_episode(bank, split, stage, sup, qry, temp, mapped, cls, lam, rho, softness)
    return -torch.cdist(query, prototype).square() / float(temp)


def select_refinement(bank, shot, eps, stage, temp, mapped, lam):
    cls, sup, qry = eps[("val", shot)]
    # rho=0 exactly recovers the inductive semantic prototype and is the conservative fallback.
    candidates = [(0.0, 1.0)] + [
        (rho, soft) for rho in REFINE_RHO_GRID if rho > 0 for soft in REFINE_SOFTNESS_GRID
    ]
    best = (-1, 0.0, 1.0)
    with torch.no_grad():
        for rho, soft in candidates:
            scores = []
            for a in range(0, len(cls), EPISODE_BATCH_SIZE):
                sl = slice(a, a + EPISODE_BATCH_SIZE)
                z = refined_logits(bank, "val", stage, sup[sl], qry[sl], temp,
                                   mapped, cls[sl], lam, rho, soft)
                scores.append((z.argmax(-1) == TARGET).float().mean(-1))
            sc = torch.cat(scores).mean().item()
            if sc > best[0] + 1e-10:
                best = (sc, float(rho), float(soft))
    return {"rho": best[1], "softness": best[2], "val_acc": best[0] * 100}


def refined_stage_logs(bank, split, shot, eps, temps, mapped, lams, refine):
    cls, sup, qry = eps[(split, shot)]; outs = []
    with torch.no_grad():
        for st in STAGES:
            parts = []
            for a in range(0, len(cls), EPISODE_BATCH_SIZE):
                sl = slice(a, a + EPISODE_BATCH_SIZE); hp = refine[st]
                z = refined_logits(bank, split, st, sup[sl], qry[sl], temps[st],
                                   None if mapped is None else mapped[st], cls[sl],
                                   lams[st], hp["rho"], hp["softness"])
                parts.append(F.log_softmax(z, -1))
            outs.append(torch.cat(parts))
    return torch.stack(outs)


def fit_fusion(logp):
    a = nn.Parameter(torch.zeros(len(STAGES), device=device))
    opt = torch.optim.Adam([a], lr=FUSION_LR); tar = TARGET.repeat(len(logp[0]))
    for _ in range(FUSION_STEPS):
        w = F.softplus(a); z = (w[:, None, None, None] * logp).sum(0)
        loss = F.nll_loss(F.log_softmax(z, -1).reshape(-1, WAY), tar)
        opt.zero_grad(); loss.backward(); opt.step()
    return F.softplus(a).detach()


def ci95(x): return 1.96 * x.std(unbiased=True).item() / math.sqrt(len(x)) * 100


def accuracy_from_logs(logp, weights, target):
    z = (weights[:, None, None, None] * logp).sum(0)
    return (z.argmax(-1) == target).float().mean(-1).cpu()


def run_one(shot, gap, provenance, sha, seed):
    eps = make_eps(shot); rows = []
    heads = train_heads(gap, shot, eps, seed); bank = hybrid_bank(gap, heads)
    temps = {st: tune_temp(bank, shot, st, eps, "val") for st in STAGES}

    # Image-only paired baseline.
    base_val = stage_logs(bank, "val", shot, eps, temps); wb = fit_fusion(base_val)
    base_test = stage_logs(bank, "test", shot, eps, temps)
    tb = TARGET.expand(base_test.shape[1], -1)
    accb = accuracy_from_logs(base_test, wb, tb)
    common = {"dataset": DATASET, "shot": shot, "seed": seed,
              "checkpoint": provenance, "sha12": sha}
    rows.append({**common, "method": "image_only", "setting": "inductive",
                 "test_acc": accb.mean().item() * 100, "ci95": ci95(accb),
                 "gain_vs_image": 0., "gain_vs_llm": 0.,
                 "lambdas": "", "refinement": "", "f1_weights":
                 ";".join(f"{v:.3f}" for v in wb.cpu().tolist())})

    # Matched transductive visual-only baseline: same SATR search, but no text prototype.
    zero_lams = {st: 0.0 for st in STAGES}
    visual_refine = {st: select_refinement(bank, shot, eps, st, temps[st], None, 0.0)
                     for st in STAGES}
    for st in STAGES:
        hp = visual_refine[st]
        print(f"  image-only SATR {st}: rho={hp['rho']:.2f}, softness={hp['softness']:.2f}, "
              f"val={hp['val_acc']:.2f}")
    visual_satr_val = refined_stage_logs(
        bank, "val", shot, eps, temps, None, zero_lams, visual_refine
    )
    w_visual_satr = fit_fusion(visual_satr_val)
    visual_satr_test = refined_stage_logs(
        bank, "test", shot, eps, temps, None, zero_lams, visual_refine
    )
    acc_visual_satr = accuracy_from_logs(visual_satr_test, w_visual_satr, tb)
    rows.append({**common, "method": "image_only_satr", "setting": "transductive",
                 "test_acc": acc_visual_satr.mean().item() * 100,
                 "ci95": ci95(acc_visual_satr),
                 "gain_vs_image": (acc_visual_satr - accb).mean().item() * 100,
                 "gain_vs_llm": 0., "lambdas": "",
                 "refinement": ";".join(
                     f"{s}:rho={visual_refine[s]['rho']:.2f},soft={visual_refine[s]['softness']:.2f}"
                     for s in STAGES),
                 "f1_weights": ";".join(
                     f"{v:.3f}" for v in w_visual_satr.cpu().tolist())})

    # Train the fixed LLM-to-visual mappers once; both LLM rows reuse them exactly.
    mappers, texts = {}, {}
    for si, st in enumerate(STAGES):
        mappers[st], texts[st], sc = train_fixed_mapper(bank, st, seed * 100 + si, LLM_TEXT[st])
        print(f"  llm {st} text-val={sc:.2f}")
    with torch.no_grad():
        mapped_val = {st: mappers[st](texts[st]["val"]) for st in STAGES}
        mapped_test = {st: mappers[st](texts[st]["test"]) for st in STAGES}
    lams = {st: select_lambda(bank, shot, eps, st, temps[st], mapped_val[st]) for st in STAGES}

    # Unchanged inductive LLM result from the supplied notebook.
    llm_val = stage_logs(bank, "val", shot, eps, temps, mapped_val, lams)
    w_llm = fit_fusion(llm_val)
    llm_test = stage_logs(bank, "test", shot, eps, temps, mapped_test, lams)
    acc_llm = accuracy_from_logs(llm_test, w_llm, tb)
    rows.append({**common, "method": "hybrid_f1_llm", "setting": "inductive",
                 "test_acc": acc_llm.mean().item() * 100, "ci95": ci95(acc_llm),
                 "gain_vs_image": (acc_llm - accb).mean().item() * 100,
                 "gain_vs_llm": 0.,
                 "lambdas": ";".join(f"{lams[s]:.2f}" for s in STAGES),
                 "refinement": "", "f1_weights":
                 ";".join(f"{v:.3f}" for v in w_llm.cpu().tolist())})

    # SATR hyperparameters and its own fusion weights are fitted on validation episodes only.
    refine = {st: select_refinement(bank, shot, eps, st, temps[st], mapped_val[st], lams[st])
              for st in STAGES}
    for st in STAGES:
        hp = refine[st]
        print(f"  SATR {st}: rho={hp['rho']:.2f}, softness={hp['softness']:.2f}, "
              f"val={hp['val_acc']:.2f}")
    satr_val = refined_stage_logs(bank, "val", shot, eps, temps, mapped_val, lams, refine)
    w_satr = fit_fusion(satr_val)
    satr_test = refined_stage_logs(bank, "test", shot, eps, temps, mapped_test, lams, refine)
    acc_satr = accuracy_from_logs(satr_test, w_satr, tb)
    rows.append({**common, "method": "hybrid_f1_llm_satr", "setting": "transductive",
                 "test_acc": acc_satr.mean().item() * 100, "ci95": ci95(acc_satr),
                 "gain_vs_image": (acc_satr - accb).mean().item() * 100,
                 "gain_vs_llm": (acc_satr - acc_llm).mean().item() * 100,
                 "lambdas": ";".join(f"{lams[s]:.2f}" for s in STAGES),
                 "refinement": ";".join(
                     f"{s}:rho={refine[s]['rho']:.2f},soft={refine[s]['softness']:.2f}" for s in STAGES),
                 "f1_weights": ";".join(f"{v:.3f}" for v in w_satr.cpu().tolist())})

    del bank, heads, mappers
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    # Paired episode gains for the four planned comparisons.
    paired = {
        "satr_without_text": acc_visual_satr - accb,
        "satr_with_text": acc_satr - acc_llm,
        "text_without_satr": acc_llm - accb,
        "text_with_satr": acc_satr - acc_visual_satr,
    }
    contrasts = [{**common, "contrast": name,
                  "gain_pp": delta.mean().item() * 100,
                  "paired_ci95_pp": ci95(delta)}
                 for name, delta in paired.items()]
    return {"methods": rows, "contrasts": contrasts}


def plot_figure4(gap, sha):
    from plot_figure4 import save_prototype_movement

    shot, seed, stage, episode_index = 1, 0, "stage3", 0
    saved_run = WORK / f"{sha}_{DATA_INDEX_HASH}_{PROMPT_HASH}_{shot}shot_seed{seed}.json"
    if not saved_run.is_file():
        raise FileNotFoundError(f"Missing completed Experiment 01 result: {saved_run}")
    rows = json.loads(saved_run.read_text(encoding="utf-8"))["methods"]
    row = next(item for item in rows if item["method"] == "hybrid_f1_llm_satr")
    stage_index = STAGES.index(stage)
    semantic_weight = float(row["lambdas"].split(";")[stage_index])
    refine_spec = dict(item.split(":", 1) for item in row["refinement"].split(";"))
    refine_settings = dict(item.split("=", 1) for item in refine_spec[stage].split(","))
    rho, softness = float(refine_settings["rho"]), float(refine_settings["soft"])

    print(f"Reconstructing {stage}, {shot}-shot, training seed {seed} for Figure 4.")
    eps = make_eps(shot)
    head = train_heads(gap, shot, eps, seed, stages=(stage,))[stage]
    bank = {split: {stage: apply_head(head, gap[split][stage])} for split in gap}
    temperature = tune_temp(bank, shot, stage, eps, "val")
    mapper, text, _ = train_fixed_mapper(bank, stage, seed * 100 + stage_index, LLM_TEXT[stage])

    selected = slice(episode_index, episode_index + 1)
    classes, support, queries = (indices[selected] for indices in eps[("test", shot)])
    with torch.inference_mode():
        query_features, anchors, prototypes = refined_episode(
            bank, "test", stage, support, queries, temperature, mapper(text["test"]),
            classes, semantic_weight, rho, softness,
        )
    class_names = [CLASS_NAMES["test"][class_id] for class_id in classes[0].tolist()]
    # Query labels are used only for the plot colors, after computing the prototypes.
    output = ROOT / "results" / "figure_04_prototype_movement"
    save_prototype_movement(
        query_features[0].cpu().numpy(), anchors[0].cpu().numpy(), prototypes[0].cpu().numpy(),
        TARGET.cpu().numpy(), class_names, output,
        {
            "dataset": DATASET, "stage": stage, "ways": WAY, "shot": shot,
            "training_seed": seed, "test_episode_seed": 27000 + shot,
            "test_episode_index_zero_based": episode_index, "queries_per_class": QUERY,
            "class_indices": classes[0].tolist(), "class_names": class_names,
            "support_indices": support[0].tolist(), "query_indices": queries[0].tolist(),
            "temperature": temperature, "lambda": semantic_weight, "rho": rho,
            "softness": softness, "refinement_steps": REFINE_STEPS,
            "checkpoint_sha12": sha, "split_sha12": DATA_INDEX_HASH, "prompt_sha12": PROMPT_HASH,
        },
    )
    print(f"Figure 4 files saved in {output}")


# ============================ RUN + COMPARISON TABLES ============================
gap = extract_features(encoder, sha)
del encoder
if args.plot_figure4:
    plot_figure4(gap, sha)
    raise SystemExit(0)

ALL = []
CONTRASTS = []
for shot in SHOTS_TO_RUN:
    print("\n" + "=" * 25, f"{DATASET} {shot}-SHOT", "=" * 25)
    for seed in SEEDS:
        result = WORK / f"{sha}_{DATA_INDEX_HASH}_{PROMPT_HASH}_{shot}shot_seed{seed}.json"
        if result.exists():
            rows = json.loads(result.read_text(encoding="utf-8"))
            print(f"Reusing completed {shot}-shot seed {seed}")
        else:
            print(f"Running {shot}-shot seed {seed}", flush=True)
            rows = run_one(shot, gap, provenance, sha, seed)
            pending = result.with_suffix(".tmp")
            pending.write_text(json.dumps(rows, indent=2), encoding="utf-8")
            pending.replace(result)
        ALL.extend(rows["methods"])
        CONTRASTS.extend(rows["contrasts"])

raw = pd.DataFrame(ALL)

# Paired contribution columns, calculated per seed from the exact same episodes.
raw["satr_gain"] = np.nan
raw["semantic_gain_same_setting"] = np.nan
for (shot, seed), ix in raw.groupby(["shot", "seed"]).groups.items():
    block = raw.loc[ix].set_index("method")
    required = {"image_only", "image_only_satr", "hybrid_f1_llm", "hybrid_f1_llm_satr"}
    assert required.issubset(block.index), f"Missing ablation row for shot={shot}, seed={seed}"
    b = block.loc["image_only", "test_acc"]
    bt = block.loc["image_only_satr", "test_acc"]
    l = block.loc["hybrid_f1_llm", "test_acc"]
    lt = block.loc["hybrid_f1_llm_satr", "test_acc"]
    raw.loc[(raw.shot == shot) & (raw.seed == seed) & (raw.method == "image_only_satr"), "satr_gain"] = bt - b
    raw.loc[(raw.shot == shot) & (raw.seed == seed) & (raw.method == "hybrid_f1_llm_satr"), "satr_gain"] = lt - l
    raw.loc[(raw.shot == shot) & (raw.seed == seed) & (raw.method == "hybrid_f1_llm"), "semantic_gain_same_setting"] = l - b
    raw.loc[(raw.shot == shot) & (raw.seed == seed) & (raw.method == "hybrid_f1_llm_satr"), "semantic_gain_same_setting"] = lt - bt

raw.to_csv(WORK / f"{DATASET}_llm_satr_component_ablation_per_seed.csv", index=False)
summary = (raw.groupby(["dataset", "shot", "method", "setting"], as_index=False, dropna=False)
           .agg(test_acc=("test_acc", "mean"), ci95=("ci95", "mean"),
                std_across_seeds=("test_acc", "std"),
                gain_vs_image=("gain_vs_image", "mean"),
                gain_vs_llm=("gain_vs_llm", "mean"),
                satr_gain=("satr_gain", "mean"),
                semantic_gain_same_setting=("semantic_gain_same_setting", "mean")))
summary = summary.round(3)
summary.to_csv(WORK / f"{DATASET}_llm_satr_component_ablation_summary.csv", index=False)
print(summary.to_string(index=False))
print("\nInterpretation:")
print("  satr_gain on image_only_satr = SATR contribution without text")
print("  satr_gain on hybrid_f1_llm_satr = SATR contribution with text")
print("  semantic_gain_same_setting on hybrid_f1_llm = LLM contribution inductively")
print("  semantic_gain_same_setting on hybrid_f1_llm_satr = LLM contribution after matched SATR")
contrasts = pd.DataFrame(CONTRASTS)
contrasts.to_csv(WORK / "miniimagenet_paired_contrasts_per_seed.csv", index=False)
contrast_summary = contrasts.groupby(["shot", "contrast"], as_index=False).agg(
    gain_pp=("gain_pp", "mean"),
    mean_per_seed_paired_ci95_pp=("paired_ci95_pp", "mean"),
    std_across_seeds_pp=("gain_pp", "std"),
)
contrast_summary.round(3).to_csv(WORK / "miniimagenet_paired_contrasts_summary.csv", index=False)
print(contrast_summary.round(3).to_string(index=False))
print("Saved results under:", WORK)
