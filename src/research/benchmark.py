"""Paired, fixed-role DouDizhu simulations. No camera, bidding, or real game state."""
from pathlib import Path
import argparse, csv, hashlib, json, platform, random, sys
from copy import deepcopy
import numpy as np

HERE = Path(__file__).resolve().parent
TABLE = HERE.parent / 'table'
sys.path.insert(0,str(TABLE))
from engine import Models, POSITIONS, deck, bombs, GameEnv

# W = installed WP checkpoints, B = comparison strategy.
# A single-seat comparison keeps both other seats unchanged.
CONFIGS = ('WWW','BWW','WBW','WWB','WBB')

class WP:
    def __init__(self,path):
        self.model = Models(path)
    def act(self,info):
        # The model gets the union of unseen cards, never opponents' separate hands.
        info.all_handcards = None
        return self.model.choose(info)

class Simple:
    """Deterministic weak baseline: shed many cards, prefer low ranks, conserve bombs."""
    def act(self,info):
        plays = [a for a in info.legal_actions if a]
        if not plays: return []
        finishing = [a for a in plays if len(a)==len(info.player_hand_cards)]
        if finishing: return finishing[0]
        if info.player_position != 'landlord' and info.last_pid != 'landlord' and [] in info.legal_actions:
            return []
        return min(plays,key=lambda a:(a in bombs,-len(a),max(a),sum(a),tuple(a)))

def simulate(deal,config,agents):
    env=GameEnv({seat:agents[c] for seat,c in zip(POSITIONS,config)})
    env.card_play_init(deepcopy(deal))
    while not env.game_over:
        env.step()
        if len(env.card_play_action_seq)>162: raise RuntimeError('Invalid game length')
    return int(env.get_winner()=='landlord'),env.num_scores['landlord'],len(env.card_play_action_seq),env.bomb_num

def hashes(path):
    return {f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(path.glob('*.ckpt'))}

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--deals',type=int,default=100)
    parser.add_argument('--seed',type=int,default=20261222)
    parser.add_argument('--opponent',type=Path,help='Optional compatible directory with three trusted checkpoints')
    parser.add_argument('--out',type=Path,default=HERE/'pilot')
    args=parser.parse_args()
    if args.deals<2:parser.error('Need at least two deals')
    args.out.mkdir(parents=True,exist_ok=True)
    rng=random.Random(args.seed)
    wp=WP(TABLE/'models')
    wp.model.torch.set_num_threads(1)
    agents={'W':wp,'B':WP(args.opponent) if args.opponent else Simple()}
    wp.model.torch.set_num_threads(1)
    meta={'deals':args.deals,'games':args.deals*len(CONFIGS),'seed':args.seed,
          'python':platform.python_version(),'torch':str(wp.model.torch.__version__),'numpy':np.__version__,
          'seat_order':POSITIONS,'W':hashes(TABLE/'models'),'B':hashes(args.opponent) if args.opponent else 'simple-v1',
          'score':'GameEnv landlord signed unit score; base 2, doubles per bomb/rocket, no bid or spring'}
    results={k:[] for k in CONFIGS}
    with (args.out/'games.csv').open('w',encoding='utf8',newline='') as f, (args.out/'deals.jsonl').open('w',encoding='utf8') as g:
        w=csv.writer(f)
        w.writerow(['deal_id','config','landlord_win','landlord_points','turns','bombs'])
        for i in range(args.deals):
            d=list(deck);rng.shuffle(d)
            deal=dict(landlord=sorted(d[:20]),landlord_down=sorted(d[20:37]),landlord_up=sorted(d[37:]),three_landlord_cards=sorted(d[17:20]))
            g.write(json.dumps(dict(deal_id=i,**deal))+'\n')
            for k in CONFIGS:
                row=simulate(deal,k,agents)
                results[k].append(row)
                w.writerow([i,k,*row])
            if (i+1)%25==0:print('deals completed',i+1,flush=True)
    runs={k:np.asarray(v) for k,v in results.items()}
    meta['landlord']={k:dict(wins=int(v[:,0].sum()),mean_score=float(v[:,1].mean())) for k,v in runs.items()}
    boot=np.random.default_rng(args.seed)
    paired={}
    for i,seat in enumerate(POSITIONS):
        base=runs[CONFIGS[i+1]][:,0]
        wp_win=runs['WWW'][:,0]
        if i: base=1-base;wp_win=1-wp_win
        diff=wp_win-base
        means=[]
        for _ in range(50):
            means.extend(boot.choice(diff,size=(100,len(diff))).mean(axis=1))
        paired[seat]={'W_wins':int(wp_win.sum()),'B_wins':int(base.sum()),'delta_pp':round(float(diff.mean()*100),2),
            'paired_bootstrap_95_pp':np.round(np.percentile(means,[2.5,97.5])*100,2).tolist()}
    meta['single_seat']=paired
    (args.out/'summary.json').write_text(json.dumps(meta,indent=2),encoding='utf8')
    print(meta['landlord'],paired)
if __name__=='__main__': main()
