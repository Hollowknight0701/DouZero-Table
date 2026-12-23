"""Synthetic one-rank recognition error at each seat's first decision. Not a win-rate estimate."""
from collections import Counter
import csv, json, random
import numpy as np
import sys, pathlib
sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from benchmark import HERE, TABLE, Models, POSITIONS
from engine import create_game, infoset, labels, DECK, derive
from auction import numbers

def main():
    directory = HERE/'pilot'
    meta=json.loads((directory/'summary.json').read_text(encoding='utf8'))
    deals=[json.loads(line) for line in (directory/'deals.jsonl').read_text().splitlines()]
    policy=Models(TABLE/'models')
    policy.torch.set_num_threads(1)
    rng=random.Random(meta['seed']+1)
    rows=[]
    for deal in deals:
        history=[]
        for seat in POSITIONS:
            bottom=deal['three_landlord_cards']
            clean=create_game('assist',seat,deal[seat],bottom)
            clean['actions']=history.copy()
            obs=infoset(clean)
            choice=policy.choose(obs)
            # Select an ordinary card from the original 17; protect public bottom cards.
            removable=Counter(obs.player_hand_cards)
            unseen=DECK-removable-Counter(c for a in history for c in a['cards'])
            if seat=='landlord':removable-=Counter(bottom)
            else:unseen-=Counter(derive(clean)['bottom'])
            possible=[(x,y) for x in sorted(removable.elements()) for y in sorted(unseen)
                      if x!=y and x<20 and y<20]
            source,target=rng.choice(possible)
            corrupt=obs.player_hand_cards.copy()
            corrupt.remove(source);corrupt.append(target);corrupt.sort()
            noisy=create_game('assist',seat,corrupt,bottom)
            noisy['actions']=history.copy()
            noisy_obs=infoset(noisy)
            alt=policy.choose(noisy_obs)
            assert choice in obs.legal_actions and alt in noisy_obs.legal_actions
            illegal=alt not in obs.legal_actions
            # Suit-only negative control: conventional S / H / C / D face codes
            # for a repeated rank map to identical ranks at the engine interface.
            def faces(shift):
                n=Counter();out=[]
                for rank in labels(obs.player_hand_cards):
                    out.append(rank if rank.endswith('王') else rank+'SHCD'[(n[rank]+shift)%4])
                    n[rank]+=1
                return out
            assert numbers(faces(0))==numbers(faces(1))==obs.player_hand_cards
            rows.append(dict(deal=deal['deal_id'],seat=seat,source=labels([source])[0],target=labels([target])[0],
                 clean=' '.join(labels(choice)) or 'pass',noisy=' '.join(labels(alt)) or 'pass',
                 changed=int(choice!=alt),unplayable=int(illegal),forced=int(len(obs.legal_actions)==1)))
            history.append(dict(player=seat,cards=choice))
    with (directory/'rank_noise.csv').open('w',encoding='utf8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    summary={}
    for seat in POSITIONS+['all']:
        records=[r for r in rows if r['seat']==seat or seat=='all']
        summary[seat]={'N':len(records),**{k:sum(r[k] for r in records) for k in ['changed','unplayable','forced']}}
    # Resample whole deals, retaining their three dependent decisions.
    boot=np.random.default_rng(meta['seed']+2)
    for k in ('changed','unplayable'):
        rates=np.array([r[k] for r in rows]).reshape(-1,3).mean(1)
        means=boot.choice(rates,size=(5000,len(rates))).mean(1)
        summary['all'][k+'_95pct']=np.round(np.percentile(means,[2.5,97.5])*100,2).tolist()
    (directory/'rank_noise.json').write_text(json.dumps(summary,indent=2),encoding='utf8')
    print(summary)
if __name__=='__main__':main()
