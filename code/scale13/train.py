"""CPU/GPU offline DAPG residual training on the complete Harvest snapshot."""
import argparse
import json
import math
import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from atlas.model import Atlas, Expert, inputs, route
from horizon.policy import history, N, TOKEN
from mc_rl.macros import MACROS
from prepare import digest, save, read

SEED = 20261220
COUNT, WIDTH, PARTS = 64, 2048, 8
EPOCHS, BATCH = 3, 512


class LargeExpert(Expert):
    """Same bounded residual as Atlas, with wider linear layers."""
    def __init__(self):
        nn.Module.__init__(self)
        self.up = nn.Linear(2 * TOKEN, WIDTH)
        self.down = nn.Linear(WIDTH, N)
        self.drop = nn.Dropout(.2)
        nn.init.normal_(self.down.weight, std=.001)
        nn.init.zeros_(self.down.bias)


def write(obj, path):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False)+"\n")
    tmp.replace(path)


def load_data(root, split, expected, smoke=False):
    cache = root/"cache"
    train = split=="train"
    if smoke:
        files = [[dict(path=f"{split}-000-{kind}.pt") for kind in ("tokens","prior")]]
        expected = len(read(cache/files[0][0]["path"])["labels"])
    else:
        files = list(zip(*(json.loads((cache/f"{split}-{kind}.json").read_text())
                           for kind in ("tokens","prior")), strict=True))
    x = torch.empty(expected, 2*TOKEN)
    aug = torch.empty_like(x) if train else None
    y = torch.empty(expected, dtype=torch.long)
    prior = torch.empty(expected,N)
    fresh = torch.empty(expected,dtype=torch.bool)
    seeds = torch.empty(expected,dtype=torch.long)
    segments = start = 0
    key = None
    for i, pair in enumerate(files):
        paths = [cache/f["path"] for f in pair]
        if not smoke:
            assert all(digest(p)==f["sha256"] for p,f in zip(paths,pair))
        t, b = map(read,paths)
        key = key or t["key"]
        assert t["key"] == b["key"] == key
        assert t["id"] == b["id"] == f"{split}-{i:03d}"
        token, reset = t["tokens"], t["reset"]
        m = len(token)
        assert reset[0] and len(b["prior"])==m
        segments += int(reset.sum())
        ids = torch.arange(m)
        low = (ids * reset).cummax(0).values
        assert (low[reset]==ids[reset]).all()
        assert reset[1:][t["seeds"][1:]!=t["seeds"][:-1]].all()
        for idx in ids.split(2048):
            seq = history(token, low, idx)
            sl = slice(start+int(idx[0]), start+int(idx[-1])+1)
            x[sl] = inputs(seq)
            if train:
                aug[sl] = inputs(seq, True)
        sl = slice(start,start+m)
        y[sl], fresh[sl],seeds[sl] = t["labels"], t["new"], t["seeds"]
        mask = token[:,-2*N:-N]>.5
        assert mask[ids,t["labels"]].all()
        prior[sl] = b["prior"].float().masked_fill(~mask,-1e8)
        start += m
    assert start==expected
    assert key["prepare.py"]==digest(Path(__file__).with_name("prepare.py"))
    assert key["manifest.json"]==digest(Path("run/manifest.json"))
    assert key["index.sqlite3"]==digest(Path("run/index.sqlite3"))
    if not smoke:
        assert segments==json.loads((root/"audit.json").read_text())[split+"_segments"]
    return x, aug, y, prior, fresh, seeds, key


@torch.no_grad()
def fit_router(x):
    # Only training observations contribute. x already contains the normalized token.
    g = torch.Generator().manual_seed(SEED)
    z = F.normalize(x[torch.randperm(len(x), generator=g)[:131072],:576],dim=-1)
    centers = z[:COUNT].clone()
    for _ in range(20):
        nearest = (z@centers.T).argmax(-1)
        sums = torch.zeros_like(centers).index_add_(0,nearest,z)
        centers = F.normalize(torch.where(sums.norm(dim=1,keepdim=True)>0,sums,centers),dim=-1)
    ids = torch.cat([route(rows,centers)[0] for rows in x.split(16384)])
    counts = torch.bincount(ids.flatten(),minlength=COUNT)
    assert int(counts.sum()) == len(x)*2
    return centers, ids, counts

def train_one(k, x, aug, labels, prior, sub, device, epochs=EPOCHS):
    # Independent seeds make an interruption between experts harmless.
    torch.manual_seed(SEED + 1 + k)
    net = LargeExpert().to(device)
    initial = net.up.weight.detach().clone()
    opt = torch.optim.AdamW(net.parameters(), lr=.00055, weight_decay=.025)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.000075)
    a,b = x[sub],aug[sub]
    distinct = (a!=b).any(-1)
    feat = torch.cat((a,b[distinct])).to(device)
    rows = torch.cat((sub,sub[distinct]))
    y = labels[rows].to(device)
    ref = prior[rows].to(device)
    target = ref.softmax(-1)
    losses = []
    for _ in range(epochs):
        total = torch.zeros((),device=device)
        for batch in torch.randperm(len(rows),device=device).split(BATCH):
            logits = ref[batch] + net(feat[batch])
            logp = logits.log_softmax(-1)
            loss = F.nll_loss(logp,y[batch]) + .1*F.kl_div(logp,target[batch],reduction="batchmean")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            opt.step()
            total += loss.detach()*len(batch)
        losses.append(float(total/len(rows)))
        sched.step()
    state = {n:v.detach().half().cpu() for n,v in net.state_dict().items()}
    movement = float((state["up.weight"].float()-initial.cpu()).norm())
    assert movement>0 and all(torch.isfinite(v).all() for v in state.values())
    assert all(math.isfinite(l) for l in losses)
    return state,dict(expert=k,routed=len(sub),augmented=int(distinct.sum()),
                      losses=losses,update_norm=movement,steps=epochs*math.ceil(len(rows)/BATCH))


@torch.inference_mode()
def combine(x, centers, experts):
    ids,w = route(x,centers)
    delta = torch.zeros(len(x),N)
    for k,net in enumerate(experts):
        r,c = torch.where(ids==k)
        for j in torch.arange(len(r)).split(1024):
            if len(j):
                delta[r[j]] += net.eval()(x[r[j]]) * w[r[j],c[j],None]
    assert torch.isfinite(delta).all()
    return delta


def metrics(scores, labels, ref):
    correct = scores.argmax(1)==labels
    was = ref.argmax(1)==labels
    return dict(n=len(labels),correct=int(correct.sum()),accuracy=float(correct.float().mean()),
                nll=float(F.cross_entropy(scores,labels)),recovered=int((correct&~was).sum()),
                lost=int((~correct&was).sum()),changed=int((scores.argmax(1)!=ref.argmax(1)).sum()))


def models_from_disk(out):
    for part in range(PARTS):
        states = read(out/f"atlas{part}.pt")
        assert len(states)==COUNT//PARTS
        for state in states:
            m = LargeExpert()
            m.load_state_dict(state)
            yield m.eval()


@torch.inference_mode()
def validate(root, out, ref_dir, report, plan, total):
    x, _, y, prior, fresh, seeds, key = load_data(root,"validation",total)
    assert key==report["input"] and int(fresh.sum())==report["validation_new"]
    centers = read(out/"centers.pt")
    delta = combine(x,centers,models_from_disk(out))
    selection = {}
    for a in plan["scales"]:
        selection[str(a)] = metrics((prior+a*delta)[~fresh],y[~fresh],prior[~fresh])
    scale = float(min(selection,key=lambda a:selection[a]["nll"]))
    save(dict(centers=centers,scale=scale),out/"router.pt")
    report.update(selection=selection,scale=scale)
    # Holdout actions and v12 predictions are used only for reporting after selection.
    old = Atlas(ref_dir).eval()
    predictions = dict(temporal=prior,v12=prior+old.scale*combine(x,old.centers,old.experts),
                       v13=prior+scale*delta)
    def subset(idx):
        return {k:metrics(scores[idx],y[idx],prior[idx]) for k,scores in predictions.items()}
    validation = {}
    for split, mask in [("all",torch.ones_like(fresh)),("legacy",~fresh),("harvest",fresh)]:
        actions = {name:subset(mask & (y==i)) for i,name in enumerate(MACROS) if (mask & (y==i)).any()}
        validation[split]=dict(summary=subset(mask),worlds=int(seeds[mask].unique().numel()),actions=actions)
    validation["worlds"] = {str(int(s)):subset(seeds==s) for s in seeds.unique()}
    report["validation"] = {k:validation[k]["summary"] for k in ("legacy","harvest","all")}
    write(validation,out/"validation.json")
    print("selected",scale,report["validation"])


def main(a):
    torch.set_num_threads(a.threads)
    start = time.monotonic()
    root = a.out
    plan = json.loads((root/"plan.json").read_text())
    assert (COUNT,WIDTH,EPOCHS)==(plan["experts"],plan["width"],plan["epochs"])
    complete = json.loads(Path("run/complete.json").read_text())
    x,aug,y,prior,new,seeds,key = load_data(root,"train",complete["train"],a.smoke)
    print(time.ctime(),"loaded",len(y), "train rows",len(seeds.unique()),"worlds")
    centers,ids,counts = fit_router(x)
    print("route distribution",counts.tolist())
    if a.smoke:
        k = int(counts.argmax())
        sub = torch.where((ids==k).any(1))[0]
        print("smoke",train_one(k,x,aug,y,prior,sub,a.device,1)[1])
        return
    if counts.min()<128:
        raise ValueError("Underpopulated expert")
    assert int(new.sum())==complete["counts"]["new_train"]
    assert not set(seeds.unique().tolist()) & set(plan["seeds"])
    nparams=sum(p.numel() for p in LargeExpert().parameters())
    report = dict(seed=SEED,threads=a.threads,device=a.device,torch=str(torch.__version__),
                  train=len(y),validation_total=complete["validation"],input=key,
                  validation_new=complete["counts"]["new_validation"],epochs=EPOCHS,
                  experts=COUNT,width=WIDTH,active=2,params_each=nparams,parameters=nparams*COUNT,
                  augmented=sum(int((u!=v).any(1).sum()) for u,v in zip(x.split(4096),aug.split(4096))),
                  batch=BATCH,kl=.1,lr=.00055,blocks=[],weight_hashes={})
    out = root/"model"
    out.mkdir(exist_ok=True)
    work = root/"checkpoints"
    work.mkdir(exist_ok=True)
    save(centers,out/"centers.pt")
    identity = dict(data=key,centers=digest(out/"centers.pt"),train=digest(Path(__file__)),
                    plan=digest(root/"plan.json"),device=a.device,threads=a.threads)
    states = []
    for i in range(COUNT):
        checkpoint = work/f"expert-{i:02}.pt"
        if checkpoint.is_file():
            payload = read(checkpoint)
            assert payload["identity"]==identity and payload["info"]["expert"]==i
            state,info = payload["state"],payload["info"]
        else:
            sub = torch.where((ids==i).any(1))[0]
            state,info = train_one(i,x,aug,y,prior,sub,a.device)
            save(dict(identity=identity,state=state,info=info),checkpoint)
        states.append(state)
        report["blocks"].append(info)
        print(time.ctime(),i,info["routed"],[round(l,5) for l in info["losses"]],round(time.monotonic()-start,2))
        if len(states)==COUNT//PARTS:
            save(states,out/f"atlas{i//len(states)}.pt")
            states = []
        write(report,out/"progress.json")
    assert sum(b["augmented"] for b in report["blocks"])==2*report["augmented"]
    assert sum(b["routed"] for b in report["blocks"])==2*len(y)
    del x,aug,y,prior,ids,new,seeds
    validate(root,out,a.atlas,report,plan,complete["validation"])
    report["weight_hashes"] = {p.name:digest(p) for p in sorted(out.glob("*.pt"))}
    report["seconds"] = round(time.monotonic()-start,2)
    write(report,out/"report.json")
    print("completed",report["seconds"])


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out",type=Path)
    p.add_argument("atlas",type=Path)
    p.add_argument("--threads",type=int,default=7)
    p.add_argument("--device",choices=["cpu","cuda"],default="cpu")
    p.add_argument("--smoke",action="store_true")
    main(p.parse_args())

