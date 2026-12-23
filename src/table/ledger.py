"""Local history of completed games. The live game id survives replays and restarts."""
from contextlib import closing,contextmanager
import sqlite3
import auction
from engine import derive

SCHEMA="""
CREATE TABLE IF NOT EXISTS rounds (
    number INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL UNIQUE,
    series INTEGER NOT NULL,
    started REAL, ended REAL NOT NULL,
    me_role TEXT NOT NULL, upper_role TEXT NOT NULL, lower_role TEXT NOT NULL,
    me_points INTEGER NOT NULL, upper_points INTEGER NOT NULL, lower_points INTEGER NOT NULL,
    winner TEXT NOT NULL,
    base INTEGER NOT NULL, bombs INTEGER NOT NULL, spring INTEGER NOT NULL,
    actions INTEGER NOT NULL,
    CHECK (me_points + upper_points + lower_points = 0)
)
"""

@contextmanager
def sync(path,s,initialize=False):
    """Stage history before replacing the live save. Reconcile again at startup."""
    with closing(sqlite3.connect(path)) as db, db:
        if initialize:db.execute(SCHEMA)
        game=s.get('game')
        if game:
            result=derive(game)
            if not result['winner']:
                # The last play was undone, possibly after clearing the totals.
                db.execute('DELETE FROM rounds WHERE game_id=?',(game['id'],))
            elif s.get('credited') is not None:
                score=auction.round_score(s,result)
                d=score['deltas']
                roles=auction.seat_roles(game['role'])
                db.execute("""INSERT INTO rounds
                    (game_id,series,started,ended,me_role,upper_role,lower_role,
                     me_points,upper_points,lower_points,winner,base,bombs,spring,actions)
                    VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(game_id) DO NOTHING""",
                    (game['id'],s['series'],s.get('started'),s['ended'],
                     roles['me'],roles['upper'],roles['lower'],
                     d['me'],d['upper'],d['lower'],result['winner'],s['base'] or 1,
                     score['bombs'],int(score['spring']),len(game['actions'])))
        yield

def page(path,index,size=10):
    with closing(sqlite3.connect(path)) as db:
        db.row_factory=sqlite3.Row
        total=db.execute('SELECT count(*) FROM rounds').fetchone()[0]
        pages=max(1,(total+size-1)//size)
        index=max(1,min(index,pages))
        rows=db.execute('SELECT * FROM rounds ORDER BY number DESC LIMIT ? OFFSET ?',
                        (size,(index-1)*size))
        return dict(total=total,page=index,pages=pages,rows=[dict(row) for row in rows])
