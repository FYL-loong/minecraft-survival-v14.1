import sys,time,json,base64,io
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from submission import agent
from survive_day.eval import evaluate,EVAL_SEEDS
from mc_rl.features import snapshot
from PIL import Image
import torch
torch.set_num_threads(1)
out=Path(__file__).resolve().parent
from survive_day.eval import agent_pov_size
class Recorder:
    pov_size=agent_pov_size(agent)
    def __init__(self):
        self.t=0
        self.frames=[]
        self.events={}
    def __call__(self,o,e):
        if self.t==0:
            print('POV',o['pov'].shape,flush=True)
            assert o['pov'].shape[:2]==(128,128)
        a=agent(o,e)
        t=self.t
        self.t+=1
        if t%500==0: print(seed,t,time.time(),flush=True)
        if t%60==0 or not agent.queue:
            s=snapshot(o)
            n=len(self.events)
            for k in ['log','planks','stick','crafting_table','wooden_pickaxe','wooden_sword','cobblestone','coal','torch','meat']:
                if s.get(k,0)>0:self.events.setdefault(k,t)
            if agent.mem.sealed:self.events.setdefault('sealed',t)
            if s.get('log',0)>=3:self.events.setdefault('log3',t)
            if t%60==0 or n!=len(self.events):
                b=io.BytesIO()
                Image.fromarray(o['pov']).save(b,'JPEG',quality=86)
                self.frames.append([t,float(s['life']),float(s['food']),str(agent.pending),base64.b64encode(b.getvalue()).decode()])
        return a
for seed in map(int,sys.argv[1:]):
    p=out/(str(seed)+'.json')
    if p.exists():continue
    agent.reset()
    r=Recorder()
    assert agent_pov_size(r)==agent_pov_size(agent)==(128,128)
    d=evaluate(r,seeds=[seed])
    print(d,flush=True)
    p.with_suffix('.tmp').write_text(json.dumps(dict(report=d,events=r.events,frames=r.frames)))
    p.with_suffix('.tmp').replace(p)

