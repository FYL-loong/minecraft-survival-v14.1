"""External recorder. Only the public pre-action observation and issued inputs are logged."""
import json
from pathlib import Path

from mc_rl.features import snapshot


class Motion:
    def __init__(self):
        self.rows=[]

    def observe(self,agent,obs,tick,action):
        if len(agent.macros)>len(self.rows):
            row=self.state(obs,tick)
            row.update(goal=agent.last_controller,macro=agent.pending,forward=0,jump=0,attack=0,
                       walk=0,back=0,side=0)
            self.rows.append(row)
        row=self.rows[-1]
        for k in ('forward','jump','attack','back'):
            row[k]+=int(action.get(k,0))
        row['side']+=int(action.get('left',0))+int(action.get('right',0))
        row['walk']+=int(bool(action.get('forward')) and not action.get('sneak'))

    @staticmethod
    def state(obs,tick):
        s=snapshot(obs)
        return dict(t=int(tick),**{k:round(float(s[k]),4) for k in
                   ('x','y','z','yaw','pitch','life','air','log','coal','torch','light','food')})

    def write(self,folder,seed,obs,tick):
        dest=Path(folder)/'motion'
        dest.mkdir(exist_ok=True)
        doc=dict(seed=int(seed),rows=self.rows,end=self.state(obs,tick))
        (dest/f'{seed}.json').write_text(json.dumps(doc,separators=(',',':'))+'\n')
