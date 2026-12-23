"""Portable UI adapter. Rules and observations come from upstream DouZero."""
from collections import Counter
from copy import deepcopy
from pathlib import Path
import random
import uuid

from douzero.env.game import GameEnv, InfoSet, bombs
from douzero.env.env import deck, get_obs

POSITIONS = ['landlord', 'landlord_down', 'landlord_up']
NAMES = dict(zip(POSITIONS, ['地主', '地主下家', '地主上家']))
LABELS = {**{i: str(i) for i in range(3, 11)}, 11:'J', 12:'Q', 13:'K', 14:'A', 17:'2', 20:'小王', 30:'大王'}
TOKENS = {v.upper(): k for k, v in LABELS.items()}
TOKENS.update({'1':14, 'X':20, 'D':30, 'SJ':20, 'BJ':30})
DECK = Counter(deck)

def parse_cards(value):
    if not isinstance(value, list) or len(value) > 20:
        raise ValueError('cards 必须是最多 20 张牌的数组')
    result = []
    for token in value:
        key = str(token).strip().upper()
        if key not in TOKENS:
            raise ValueError('无法识别的牌面：' + str(token))
        result.append(TOKENS[key])
    if Counter(result) - DECK:
        raise ValueError('同点数最多四张，大小王各一张')
    return sorted(result)

def labels(cards):
    return [LABELS[c] for c in cards]

def legal_actions(hand, history):
    env = GameEnv({})
    env.acting_player_position = 'landlord'
    env.info_sets['landlord'].player_hand_cards = sorted(hand)
    env.card_play_action_seq = [a['cards'] for a in history]
    return env.get_legal_card_play_actions()

def create_game(mode, role='random', hand=None, bottom=None):
    if mode not in ['pve', 'assist']:
        raise ValueError('模式无效')
    if role == 'random' and mode == 'pve':
        role = random.choice(POSITIONS)
    if role not in POSITIONS:
        raise ValueError('请选择我方身份')
    game = {'id': uuid.uuid4().hex, 'mode': mode, 'role': role, 'actions': [], 'hand': hand, 'bottom': bottom, 'deal': None}
    if mode == 'pve':
        cards = deck.copy()
        random.SystemRandom().shuffle(cards)
        game['deal'] = {'landlord': sorted(cards[:20]), 'landlord_down': sorted(cards[20:37]), 'landlord_up': sorted(cards[37:])}
        game['bottom'] = sorted(cards[17:20])
        game['hand'] = game['deal'][role].copy()
    validate_setup(game)
    return game

def validate_setup(game):
    hand, bottom, role = game['hand'], game['bottom'], game['role']
    if hand is not None:
        if len(hand) != (20 if role == 'landlord' else 17):
            raise ValueError('地主初始手牌必须 20 张（含底牌），农民 17 张')
        if Counter(hand) - DECK:
            raise ValueError('初始手牌数量重复超限')
    if bottom is not None and (len(bottom) != 3 or Counter(bottom) - DECK):
        raise ValueError('地主公共底牌必须为三张有效牌')
    if hand is not None and bottom is not None:
        if role == 'landlord' and Counter(bottom) - Counter(hand):
            raise ValueError('地主的三张底牌必须包含在我方 20 张手牌中')
        if role != 'landlord' and (Counter(hand) + Counter(bottom)) - DECK:
            raise ValueError('我方手牌与地主底牌重复超出整副牌数量')

def ready(game):
    return game['hand'] is not None and game['bottom'] is not None

def derive(game):
    played = {p: [] for p in POSITIONS}
    counts = {'landlord':20, 'landlord_down':17, 'landlord_up':17}
    last = {p: [] for p in POSITIONS}
    bottom = (game['bottom'] or []).copy()
    last_pid, bomb_num, winner = 'landlord', 0, None
    for a in game['actions']:
        p, cards = a['player'], a['cards']
        played[p].extend(cards)
        counts[p] -= len(cards)
        last[p] = cards.copy()
        if cards:
            last_pid = p
        if cards in bombs:
            bomb_num += 1
        if p == 'landlord':
            for c in cards:
                if c in bottom:
                    bottom.remove(c)
        if counts[p] == 0:
            winner = 'landlord' if p == 'landlord' else 'farmer'
    # A corrected home move may replace a misread rank. Keep the actual
    # move for comparisons, and debit only the cards the player selected.
    spent = Counter(c for a in game['actions'] if a['player']==game['role']
                    for c in a.get('debit',a['cards']))
    own = sorted((Counter(game['hand'] or []) - spent).elements())
    turn = POSITIONS[len(game['actions']) % 3]
    return dict(played=played, counts=counts, last=last, bottom=bottom, last_pid=last_pid, bomb_num=bomb_num, winner=winner, hand=own, turn=turn)

def infoset(game, player=None):
    d = derive(game)
    p = player or game['role']
    if not ready(game) or d['winner'] or d['turn'] != p:
        raise ValueError('当前还未轮到该玩家决策')
    if game['mode'] == 'pve':
        hand = sorted((Counter(game['deal'][p]) - Counter(d['played'][p])).elements())
    else:
        if p != game['role']:
            raise ValueError('辅助模式不知道对手手牌')
        hand = d['hand']
    all_played = sum(d['played'].values(), [])
    unknown = sorted((DECK - Counter(hand) - Counter(all_played)).elements())
    info = InfoSet(p)
    info.player_hand_cards = hand
    info.num_cards_left_dict = d['counts']
    info.three_landlord_cards = d['bottom']
    info.card_play_action_seq = [a['cards'].copy() for a in game['actions']]
    info.other_hand_cards = unknown
    info.legal_actions = legal_actions(hand, game['actions'])
    seq = info.card_play_action_seq
    info.last_move = (seq[-1] or (seq[-2] if len(seq) > 1 else [])) if seq else []
    info.last_two_moves = (list(reversed(seq[-2:])) + [[], []])[:2]
    info.last_move_dict = d['last']
    # The model's per-seat feature has only four slots per ordinary rank.
    # A disputed historical count must not overflow that encoding. Keep
    # the complete action sequence, including explicitly accepted conflicts.
    info.played_cards = {seat: sorted((Counter(values) & DECK).elements())
                         for seat,values in d['played'].items()}
    info.last_pid = d['last_pid']
    info.bomb_num = d['bomb_num']
    return info

class RecordConflict(ValueError):
    def __init__(self,message,choices=(),required=0):
        super().__init__(message)
        self.choices=labels(sorted(choices))
        self.required=required

def play(game, player, cards, *, accept_record=False, replace=None):
    if not ready(game):
        raise ValueError('请先录入初始手牌和三张底牌')
    d = derive(game)
    if d['winner']:
        raise ValueError('本局已经结束')
    if player != d['turn']:
        raise ValueError('当前应由' + NAMES[d['turn']] + '出牌')
    cards = sorted(cards)
    if len(cards) > d['counts'][player] or Counter(cards) - DECK:
        raise ValueError('出牌张数超过剩余手牌或整副牌数量')
    # Shape, comparison and turn rules never depend on an override.
    if cards not in legal_actions(cards, game['actions']):
        raise ValueError('牌型不合法、无法压过上一手，或本轮领出不能不出')
    action={'player':player,'cards':cards}
    conflict=None
    if game['mode']=='pve':
        if Counter(cards)-Counter(infoset(game,player).player_hand_cards):
            raise ValueError('出牌包含不在手中的牌')
    elif player==game['role']:
        held=Counter(d['hand'])
        missing=Counter(cards)-held
        if missing:
            choices=held-Counter(cards)
            conflict=RecordConflict('我方手牌记录中缺少 '+'、'.join(labels(missing.elements()))+'。请选出手牌中记错的点数，本手将扣除所选牌。',choices.elements(),sum(missing.values()))
            if accept_record:
                selected=parse_cards(replace or [])
                if len(selected)!=conflict.required or Counter(selected)-choices:
                    raise ValueError('请按提示选择要从我方手牌扣除的牌。')
                action['debit']=sorted(list((held & Counter(cards)).elements())+selected)
    else:
        held=Counter(d['hand'])
        shown=Counter(c for seq in d['played'].values() for c in seq)
        reserved=Counter(d['bottom']) if game['role']!='landlord' and player!='landlord' else Counter()
        details=[]
        for n,count in Counter(cards).items():
            total=held[n]+shown[n]+reserved[n]+count
            if total>DECK[n]:
                extra=f'，地主底牌还留有 {reserved[n]} 张' if reserved[n] else ''
                details.append(f'{LABELS[n]} 已出 {shown[n]} 张，我方手牌记有 {held[n]} 张{extra}。本手再出 {count} 张，共 {total} 张，超过整副牌的 {DECK[n]} 张。')
        if details:conflict=RecordConflict(' '.join(details))
    candidate = deepcopy(game)
    candidate['actions'].append(action)
    after = derive(candidate)
    if (player=='landlord' and len(after['bottom']) > after['counts']['landlord']
            and len(after['bottom'])-after['counts']['landlord'] > len(d['bottom'])-d['counts']['landlord']):
        conflict=conflict or RecordConflict('按当前记录，地主剩余牌数不足以容纳尚未打出的底牌。')
    if conflict:
        if game['mode']!='assist' or not accept_record:raise conflict
        action['recordConflict']=str(conflict)
    game['actions'] = candidate['actions']

class Models:
    def __init__(self, model_dir):
        import torch
        from douzero.dmc.models import model_dict
        self.torch = torch
        torch.set_num_threads(2)
        self.models = {}
        for p in POSITIONS:
            model = model_dict[p]()
            weights = torch.load(Path(model_dir) / (p + '.ckpt'), map_location='cpu', weights_only=True)
            model.load_state_dict(weights, strict=True)
            model.eval()
            self.models[p] = model

    def choose(self, info):
        torch = self.torch
        if len(info.legal_actions) == 1:
            return info.legal_actions[0].copy()
        obs = get_obs(info)
        scores = []
        with torch.inference_mode():
            for start in range(0, len(info.legal_actions), 256):
                z = torch.from_numpy(obs['z_batch'][start:start+256])
                x = torch.from_numpy(obs['x_batch'][start:start+256])
                scores.append(self.models[info.player_position](z, x, return_value=True)['values'].flatten())
        index = int(torch.cat(scores).argmax())
        return info.legal_actions[index].copy()

def advance_ai(game, models):
    while ready(game) and game['mode'] == 'pve':
        d = derive(game)
        if d['winner'] or d['turn'] == game['role']:
            break
        play(game, d['turn'], models.choose(infoset(game, d['turn'])))

