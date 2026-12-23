"""Three-seat auction. Seats follow play order: self, next, previous."""
from collections import Counter
import secrets,time
from engine import POSITIONS,create_game,parse_cards,derive

SEATS=['我方','下家','上家']
def rank(x):
    return x if x in ('小王','大王') else x[:-1]
def numbers(cards):
    return parse_cards([rank(x) for x in cards])
def empty_stats():
    return dict(points=0,wins=0,losses=0)

def empty_opponents():
    return dict(upper=empty_stats(),lower=empty_stats())

def fresh():
    return dict(rev=0,stage='hand',hand=[],bottom=[],game=None,upper='left',
        bids=[],first=secrets.randbelow(3),early=False,base=0,started=None,ended=None,
        stats=empty_stats(),opponents=empty_opponents(),series=1,credited=None)

def seat_roles(role):
    i=POSITIONS.index(role)
    return dict(me=role,upper=POSITIONS[i-1],lower=POSITIONS[(i+1)%3])

def seat_deltas(role,delta):
    # The saved credit is our own signed score. Both farmers earn the same.
    farmer=-delta//2 if role=='landlord' else delta
    return {seat:(-2*farmer if pos=='landlord' else farmer)
            for seat,pos in seat_roles(role).items()}

def record(stats,delta,direction=1):
    stats['points']+=direction*delta
    stats['wins' if delta>0 else 'losses']+=direction

def update_scores(s,delta,direction):
    amounts=seat_deltas(s['game']['role'],delta)
    record(s['stats'],delta,direction)
    for seat,stats in s['opponents'].items():
        record(stats,amounts[seat],direction)

def round_score(s,result):
    """Use one calculation for the settlement panel and cumulative points."""
    g=s['game']
    c=Counter(a['player'] for a in g['actions'] if a['cards'])
    spring=(result['winner']=='landlord' and not(c['landlord_up']+c['landlord_down'])) or (result['winner']=='farmer' and c['landlord']==1)
    bombs=result['bomb_num']
    unit=(s.get('base') or 1)*2**(bombs+int(spring))
    landlord=g['role']=='landlord'
    won=(result['winner']=='landlord')==landlord
    delta=unit*(2 if landlord else 1)*(1 if won else -1)
    return dict(bombs=bombs,spring=spring,unit=unit,delta=delta,deltas=seat_deltas(g['role'],delta))

def settle(s,result):
    # Saved atomically with the winning move. Reading /state never adds points.
    if not result['winner'] or s.get('credited') is not None:return
    delta=round_score(s,result)['delta']
    update_scores(s,delta,1)
    s['credited']=delta
    s['ended']=time.time()

def bid_hint(hand,highest):
    # A transparent heuristic, independent of the hidden bottom and play weights.
    cnt=Counter(numbers(hand))
    power=cnt[30]*4+cnt[20]*2+cnt[17]*2+cnt[14]+sum(4 for n in cnt.values() if n==4)
    if cnt[30] and cnt[20]:power+=3
    strength=3 if power>=10 else 2 if power>=7 else 1 if power>=5 else 0
    return strength if strength>highest else 0

def start(s,role):
    cards=s['hand']+(s['bottom'] if role=='landlord' else [])
    s.update(game=create_game('assist',role,numbers(cards),numbers(s['bottom'])),stage='play')
    s['ended']=None

def bid(s,msg):
    if s['stage']!='bid':raise ValueError('当前不在叫分阶段')
    if not s['bids']:
        first=msg.get('first',s['first'])
        side=msg.get('upper',s['upper'])
        if type(first)!=int or first not in range(3) or side not in ('left','right'):raise ValueError('座位无效')
        s.update(first=first,upper=side)
    n=msg.get('points')
    if type(n)!=int or n not in (0,1,2,3) or (n and n<=s['base']):raise ValueError('只能叫更高的分或不叫')
    seat=(s['first']+len(s['bids']))%3
    s['bids'].append(dict(seat=seat,points=n))
    s['base']=max(s['base'],n)
    if n==3 or len(s['bids'])==3:
        if not s['base']:
            s.update(stage='redeal',ended=time.time())
        else:s.update(stage='bottom',bottom=[])

def auction_role(s):
    winner=max(s['bids'],key=lambda x:x['points'])['seat']
    return POSITIONS[(-winner)%3]

def back(s):
    g=s['game']
    s['ended']=None
    if g and g['actions']:
        delta=s.get('credited')
        if delta is not None:
            update_scores(s,delta,-1)
            s['credited']=None
        g['actions'].pop()
        return s
    if g:
        s['game']=None
        if not s.get('bids'):
            s['stage']='role'
            return s
        s.update(stage='bottom',bottom=[])
        return s
    if s.get('bids'):
        s['bids'].pop()
        s.update(stage='bid',base=max([0]+[v['points'] for v in s['bids']]))
    elif s['stage']=='role':s.update(stage='bottom',bottom=[])
    elif s['stage'] in ('bottom','bid'):s.update(stage='hand',bottom=[])
    elif s['hand']:s['hand']=[]
    return s

def extra(s,out):
    if s['stage']=='bid':
        out['bottom']=[]
        out['hint']=bid_hint(s['hand'],s['base'])
    g=s['game']
    if not g:return
    out['used']=[c for a in g['actions'] for c in a.get('faces',[])]
    out['actual']=sum(bool(a['cards']) for a in g['actions'])
    out['base']=s.get('base',0)
    if out.get('winner'):
        out['base']=out['base'] or 1
        out['score']=round_score(s,derive(g))

class SuitConflict(ValueError):
    """Same physical card in two places, subject to rank validation in play()."""
    def __init__(self,message,faces):
        super().__init__(message)
        self.faces=sorted(faces)

def verify_faces(s,p,cards):
    g=s['game']
    known={x for a in g['actions'] for x in a.get('faces',[])}
    own=set(s['hand']+(s['bottom'] if g['role']=='landlord' else []))
    seen=set(cards)
    conflicts=known & seen
    if p==g['role']:conflicts.update(seen-own)
    else:conflicts.update(seen & own)
    if p!='landlord':conflicts.update(seen & set(s['bottom']))
    if conflicts.intersection({'小王','大王'}):
        raise ValueError('大小王各只有一张，请核对已出牌和手牌记录。')
    if conflicts:
        raise SuitConflict('花色与手牌、底牌或已出牌记录冲突。',conflicts)

def migrate(s):
    changed=False
    if 'opponents' not in s:
        s['opponents']=empty_opponents()
        # Older saves only retain seat assignments for the current game.
        if s.get('credited') is not None and s.get('game'):
            amounts=seat_deltas(s['game']['role'],s['credited'])
            for seat,stats in s['opponents'].items():
                record(stats,amounts[seat])
        changed=True
    # Preserve the current hand and any bids on upgrading an early-scan game.
    if s.get('early'):
        s['early']=False
        if s['stage']=='bottom' and not s['bids']:s['stage']='bid'
        if s['stage']=='bid':s['bottom']=[]
        changed=True
    if changed:s['rev']+=1
    return changed
