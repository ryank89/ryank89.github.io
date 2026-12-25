#!/usr/bin/env python3
"""The weekly challenge for the Down Six iPhone game: the three biggest late drives of last week, pro and college.

  python3 weekly.py [--date 2026-12-22] [--out downsix/weekly.json] [--data folder-with-parquet-files]

Every late scoring drive by a team that won is rated by how much it raised that team's chance to win (win probability added). The best three from
three different games are kept. A week with fewer (a title game, or the off-season) is filled from the same week of an earlier season, or any week.
Only facts go into the file: down, distance, spot, clock, score and the result of each play. No player names, no team nicknames, no logos.
Data: nflverse play-by-play and SportsDataverse college play-by-play, both CC BY 4.0."""
import argparse, datetime as dt, json, os, random, re, sys, urllib.request
from collections import Counter
from pathlib import Path
import pandas as pd, pyarrow.parquet as pq
PRO = 'https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{}.parquet'
COL = 'https://github.com/sportsdataverse/sportsdataverse-data/releases/download/espn_cfb_pbp/play_by_play_{}.parquet'
A = argparse.ArgumentParser(); A.add_argument('--date'); A.add_argument('--out', default='downsix/weekly.json'); A.add_argument('--data', default='/tmp/downsix'); A = A.parse_args()
nn = lambda v: None if v is None or v != v else v
secs = lambda c: (lambda m: int(m[1]) * 60 + int(m[2]) if m else None)(re.match(r'^(\d+):(\d\d)$', str(c or '')))
fmt = lambda s: f'{s // 60}:{s % 60:02d}'

def load(url, season, cols):
    f = Path(A.data) / (('pro' if 'nfl' in url else 'col') + f'{season}.parquet'); f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        try: urllib.request.urlretrieve(url.format(season), f)
        except Exception as e: print('no data for', season, e); f.unlink(missing_ok=True); return None
    have = set(pq.read_schema(f).names); return pq.read_table(f, columns=[c for c in cols if c in have]).to_pandas()

# ---------- pro ----------
CITY = dict(ARI='Arizona', ATL='Atlanta', BAL='Baltimore', BUF='Buffalo', CAR='Carolina', CHI='Chicago', CIN='Cincinnati', CLE='Cleveland', DAL='Dallas', DEN='Denver', DET='Detroit', GB='Green Bay', HOU='Houston', IND='Indianapolis', JAX='Jacksonville', KC='Kansas City', LA='Los Angeles', LAC='Los Angeles', LV='Las Vegas', OAK='Oakland', MIA='Miami', MIN='Minnesota', NE='New England', NO='New Orleans', NYG='New York', NYJ='New York', PHI='Philadelphia', PIT='Pittsburgh', SD='San Diego', SEA='Seattle', SF='San Francisco', STL='St. Louis', TB='Tampa Bay', TEN='Tennessee', WAS='Washington')
WEST = {'SF', 'SEA', 'OAK', 'LV', 'LA', 'LAC', 'SD', 'ARI', 'DEN'}
PC = 'game_id game_date week season_type home_team away_team posteam defteam drive fixed_drive qtr time down ydstogo yardline_100 yards_gained complete_pass incomplete_pass sack touchdown td_team play_type air_yards pass_location posteam_score defteam_score home_score away_score field_goal_result kick_distance qb_spike qb_kneel qb_scramble penalty roof temp start_time weather location wp wpa'.split()

def pro_step(r, nx):
    k = [None, int(r['qtr']), fmt(secs(r['time'])) if secs(r['time']) is not None else None, int(r['down']), int(r['ydstogo']), int(r['yardline_100'])]; y = int(nn(r['yards_gained']) or 0); pt = r['play_type']; moved = (k[5] - int(nx['yardline_100'])) if nx is not None else None; one = lambda c: nn(r[c]) == 1
    if pt == 'no_play' or (pt is None and one('penalty')):
        if moved is None: return None
        return [0] + k[1:] + [f'Flag. Up {moved} yards.' if moved > 0 else f'Flag. Back {-moved} yards.' if moved < 0 else 'Flag on the play.']
    if one('qb_spike'): return [0] + k[1:] + ['Spike. Clock stops.']
    if one('qb_kneel'): return [0] + k[1:] + ['Kneel to center the ball.']
    if pt == 'field_goal': return [0] + k[1:] + [f"{int(r['kick_distance'])}-yard kick. Good."] if r['field_goal_result'] == 'made' else None
    if nx is not None and moved != y: return None
    td = one('touchdown') and r['td_team'] == r['posteam']
    if one('complete_pass') or one('incomplete_pass') or one('sack'):
        o = 's' if one('sack') else 'c' if one('complete_pass') else 'i'; a = nn(r['air_yards']); l = nn(r['pass_location'])
        return [1] + k[1:] + [o, y if o != 'i' else 0, int(a) if a is not None and o != 's' else None, l[0] if l and o != 's' else None, 1 if td else 0]
    if pt == 'run' or one('qb_scramble'):
        q = one('qb_scramble')
        return [0] + k[1:] + [('Quarterback scrambles. Touchdown.' if q else 'Punched in on the ground. Touchdown.' if k[5] <= 3 else f'Run for {k[5]}. Touchdown.') if td else f'Quarterback scrambles for {y}.' if q and y > 0 else f'Run for {y}.' if y > 0 else f'Run loses {-y}.' if y < 0 else 'No gain on the ground.']
    return None

def pro_scene(w):
    if w.roof in ('dome', 'closed', 'open'): return 'dome'
    mo = int(w.game_date[5:7]); t = nn(w.temp); late = mo in (11, 12, 1, 2)
    if re.search(r'\bsnow', str(w.weather or ''), re.I) and t is not None and t <= 36: return 'snow'
    if t is not None and t <= 40 and late: return 'cold'
    m = re.search(r'(\d\d):\d\d(:\d\d)?$', str(w.start_time)); h = int(m[1]) if m else 13; west = w.home_team in WEST
    if h >= 18: return 'night'
    if h >= 15: return ('dusk' if late else 'day') if west else ('night' if late else 'dusk')
    return 'dusk' if mo in (12, 1) and not west else 'day'

def pro_round(y, w, post):
    return f'Week {w}, {y}' if not post else ['Wild card round', 'Divisional round', 'Conference title game', 'Championship game'][min(3, max(0, w - (19 if y >= 2021 else 18)))]

def pro(season, d0, d1):
    p = load(PRO, season, PC); out = []
    if p is None: return out
    p = p[(p.game_date >= d0) & (p.game_date <= d1)]
    for g, G in p.groupby('game_id', sort=False):
        w = G.iloc[0]
        if nn(w.home_score) is None or w.home_score == w.away_score: continue
        win = w.home_team if w.home_score > w.away_score else w.away_team
        for _, X in G[G.qtr >= 4].groupby('fixed_drive', sort=False):
            X = X[X.down.notna() & X.posteam.notna()]
            if not len(X) or X.iloc[0].posteam != win: continue
            R = X[X.posteam == win].to_dict('records'); f, la = R[0], R[-1]; diff = int(f['posteam_score'] - f['defteam_score']); td = nn(la['touchdown']) == 1 and la['td_team'] == win; fg = la['field_goal_result'] == 'made'
            if not (td or fg) or not -16 <= diff <= 0 or (fg and diff < -3): continue
            st = [pro_step(r, R[i + 1] if i + 1 < len(R) else None) for i, r in enumerate(R)]
            if any(s is None for s in st): continue
            home = win == w.home_team; c = 'Neutral site' if w.location == 'Neutral' else CITY[w.home_team]; q = int(f['qtr'])
            out.append(dict(id=f"{g}_{int(nn(f['drive']) or 0)}", game=g, wpa=float(sum(nn(r['wpa']) or 0 for r in R)), c=c, d=w.game_date, rd=pro_round(season, int(w.week), w.season_type == 'POST'), off=CITY[win], de=CITY[w.away_team if home else w.home_team], diff=diff, q=q, ck=st[0][2] or '', yl=st[0][5], res='TD' if td else 'FG', p=int(w.season_type == 'POST'), sc=pro_scene(w), st=st))
    return out

# ---------- college: a school goes by its state where the state alone is its name, by its town everywhere else ----------
STATE = set('Alabama|Arizona|Arkansas|California|Colorado|Delaware|Florida|Georgia|Idaho|Illinois|Indiana|Iowa|Kansas|Kentucky|Louisiana|Maine|Maryland|Michigan|Minnesota|Missouri|Montana|Nebraska|Nevada|New Hampshire|New Mexico|North Carolina|North Dakota|Ohio|Oklahoma|Oregon|Rhode Island|South Carolina|South Dakota|Tennessee|Texas|Utah|Virginia|Washington|West Virginia|Wisconsin|Wyoming'.split('|'))
TOWN = dict(x.split('=') for x in '''Air Force=Colorado Springs|Akron=Akron|App State=Boone|Appalachian State=Boone|Arizona State=Tempe|Arkansas State=Jonesboro|Army=West Point|Auburn=Auburn|BYU=Provo|Ball State=Muncie|Baylor=Waco|Boise State=Boise|Boston College=Chestnut Hill|Bowling Green=Bowling Green|Buffalo=Buffalo|Central Michigan=Mount Pleasant|Charlotte=Charlotte|Cincinnati=Cincinnati|Clemson=Clemson|Coastal Carolina=Conway|Colorado State=Fort Collins|Duke=Durham|East Carolina=Greenville|Eastern Michigan=Ypsilanti|Florida Atlantic=Boca Raton|Florida International=Miami|Florida State=Tallahassee|Fresno State=Fresno|Georgia Southern=Statesboro|Georgia State=Atlanta|Georgia Tech=Atlanta|Hawai'i=Honolulu|Houston=Houston|Iowa State=Ames|Jacksonville State=Jacksonville, Alabama|James Madison=Harrisonburg|Kansas State=Manhattan|Kennesaw State=Kennesaw|Kent State=Kent|LSU=Baton Rouge|Liberty=Lynchburg|Louisiana Tech=Ruston|Louisville=Louisville|Marshall=Huntington|Massachusetts=Amherst|UMass=Amherst|Memphis=Memphis|Miami=Miami|Miami (OH)=Oxford, Ohio|Michigan State=East Lansing|Middle Tennessee=Murfreesboro|Mississippi State=Starkville|Missouri State=Springfield|NC State=Raleigh|Navy=Annapolis|New Mexico State=Las Cruces|North Dakota State=Fargo|North Texas=Denton|Northern Illinois=DeKalb|Northwestern=Evanston|Notre Dame=South Bend|Ohio State=Columbus|Oklahoma State=Stillwater|Old Dominion=Norfolk|Ole Miss=Oxford|Oregon State=Corvallis|Penn State=State College|Pittsburgh=Pittsburgh|Purdue=West Lafayette|Rice=Houston|Rutgers=Piscataway|SMU=Dallas|Sacramento State=Sacramento|Sam Houston=Huntsville|San Diego State=San Diego|San José State=San Jose|South Alabama=Mobile|South Florida=Tampa|Southern Miss=Hattiesburg|Stanford=Palo Alto|Syracuse=Syracuse|TCU=Fort Worth|Temple=Philadelphia|Texas A&M=College Station|Texas State=San Marcos|Texas Tech=Lubbock|Toledo=Toledo|Troy=Troy|Tulane=New Orleans|Tulsa=Tulsa|UAB=Birmingham|UCF=Orlando|UCLA=Westwood|UConn=Storrs|Connecticut=Storrs|UL Monroe=Monroe|UNLV=Las Vegas|USC=Los Angeles|UTEP=El Paso|UTSA=San Antonio|Utah State=Logan|Vanderbilt=Nashville|Virginia Tech=Blacksburg|Wake Forest=Winston-Salem|Washington State=Pullman|Western Kentucky=Bowling Green, Kentucky|Western Michigan=Kalamazoo'''.split('|'))
HOMETOWN = dict(Alabama='Tuscaloosa', Arizona='Tucson', Arkansas='Fayetteville', California='Berkeley', Colorado='Boulder', Delaware='Newark', Florida='Gainesville', Georgia='Athens', Idaho='Moscow', Illinois='Champaign', Indiana='Bloomington', Iowa='Iowa City', Kansas='Lawrence', Kentucky='Lexington', Louisiana='Lafayette', Maryland='College Park', Michigan='Ann Arbor', Minnesota='Minneapolis', Missouri='Columbia', Nebraska='Lincoln', Nevada='Reno', Ohio='Athens', Oklahoma='Norman', Oregon='Eugene', Tennessee='Knoxville', Texas='Austin', Utah='Salt Lake City', Virginia='Charlottesville', Washington='Seattle', Wisconsin='Madison', Wyoming='Laramie', **{'New Mexico': 'Albuquerque', 'North Carolina': 'Chapel Hill', 'South Carolina': 'Columbia', 'West Virginia': 'Morgantown'})
name = lambda n: n if n in STATE else TOWN.get(n)
CC = ['game_id', 'drive.id', 'week', 'season_type', 'wallclock', 'homeTeamName', 'awayTeamName', 'start.pos_team.name', 'homeFinalScore', 'awayFinalScore', 'period.number', 'clock.displayValue', 'drive.start.clock.displayValue', 'start.down', 'start.distance', 'start.yardsToEndzone', 'type.text', 'text', 'start.pos_team_score', 'start.def_pos_team_score', 'yds_receiving', 'yds_rushed', 'yds_sacked', 'statYardage', 'air_yards', 'pass_direction', 'yds_fg', 'penalty_flag', 'wpa', 'wp_before', 'game_play_number', 'rusher_player_name', 'passer_player_name']
PASS = {'Pass Completion', 'Pass Reception', 'Passing Touchdown'}; SKIP = {'Timeout', 'Kickoff', 'Extra Point Good', 'Extra Point Missed', 'Two-Point Conversion Good', 'Two-Point Conversion Failed', 'Kickoff Return (Offense)', 'End Period', 'End of Half', 'End of Game', 'End of Regulation'}

def college(season, d0, d1):
    p = load(COL, season, CC); out = []
    if p is None or 'wallclock' not in p or p.wallclock.isna().all(): return out
    # a night game in the west ends after midnight UTC, so the day is taken nine hours back
    p['day'] = (pd.to_datetime(p.wallclock, errors='coerce', utc=True) - pd.Timedelta(hours=9)).dt.strftime('%Y-%m-%d'); first = p.groupby('game_id').day.min(); p['day'] = p.game_id.map(first); p = p[(p.day >= d0) & (p.day <= d1)]
    for (gid, dr), g in p[p['period.number'] >= 4].groupby(['game_id', 'drive.id'], sort=False):
        g = g[~g['type.text'].isin(SKIP)].sort_values('game_play_number'); g = g[g['start.down'].between(1, 4)]
        if not len(g): continue
        f = g.iloc[0]; off = f['start.pos_team.name']; home = off == f.homeTeamName; other = f.awayTeamName if home else f.homeTeamName
        if nn(f.homeFinalScore) is None or (f.homeFinalScore > f.awayFinalScore) != home or not name(off) or not name(other) or name(off) == name(other) or (g['start.pos_team.name'] != off).any(): continue
        L = g.to_dict('records'); la = L[-1]; lt = la['type.text']; diff = int(f['start.pos_team_score'] - f['start.def_pos_team_score']); q = int(f['period.number'])
        td = lt in ('Passing Touchdown', 'Rushing Touchdown'); fg = lt == 'Field Goal Good'
        if not (td or fg) or not -16 <= diff <= 0 or (fg and diff < -3): continue
        qb = Counter(r['passer_player_name'] for r in L if isinstance(r['passer_player_name'], str)).most_common(1); qb = qb[0][0] if qb else None; st = []; ok = True; prev = None
        for i, r in enumerate(L):
            nx = L[i + 1] if i + 1 < len(L) else None; T = r['type.text']; tx = str(r['text'] or ''); low = tx.lower(); yl = int(r['start.yardsToEndzone']); dist = int(r['start.distance']); down = int(r['start.down']); d = yl - int(nx['start.yardsToEndzone']) if nx else (yl if td else 0)
            if not 1 <= dist <= yl: dist = yl
            end = secs(r['clock.displayValue']) if q == 4 else None; ck = None # the log times a play when it ends, so the clock before the snap is known only where it was stopped
            if q == 4 and end is not None:
                if i == 0: s = secs(r['drive.start.clock.displayValue']); ck = s if s is not None and s >= end else end
                elif prev and (prev['type.text'] in ('Pass Incompletion', 'Penalty') or 'out of bounds' in str(prev['text']).lower() or 'out-of-bounds' in str(prev['text']).lower()): ck = secs(prev['clock.displayValue'])
                if ck is not None and ck < end: ck = None
            if prev is not None: # downs and distances have to follow from the play before
                pd_, pn, pyl = int(prev['start.distance']), int(prev['start.down']), int(prev['start.yardsToEndzone']); moved = pyl - yl; flag = 'enalty' in str(prev['text']) or bool(nn(prev['penalty_flag']))
                if not flag and not (down == 1 if moved >= pd_ else down == pn + 1): ok = False
                if q == 4 and secs(prev['clock.displayValue']) is not None and end is not None and end > secs(prev['clock.displayValue']): ok = False
            b = [int(r['period.number']), fmt(ck) if ck is not None else None, down, dist, yl]; e = fmt(end) if end is not None else None; side = {'left': 'l', 'right': 'r', 'middle': 'm'}.get(r['pass_direction']); air = nn(r['air_yards']); air = int(air) if air is not None else None; pen = 'penalty' in low
            if T in PASS:
                y = yl if T == 'Passing Touchdown' else d; v = nn(r['yds_receiving'])
                if pen or 'fumble' in low or (v is not None and T != 'Passing Touchdown' and abs(int(v) - d) > 1): ok = False
                st.append([1] + b + ['c', y, None if air is not None and air > yl + 9 else air, side, int(T == 'Passing Touchdown'), e])
            elif T == 'Pass Incompletion':
                if d != 0: ok = False
                st.append([0] + b + ['Spike. Clock stops.', e] if 'spike' in low or low.startswith('team pass') else [1] + b + ['i', 0, air, side, 0, e])
            elif T == 'Sack':
                if pen or 'fumble' in low or d > 0: ok = False
                st.append([1] + b + ['s', d, None, None, 0, e])
            elif T in ('Rush', 'Rushing Touchdown'):
                me = r['rusher_player_name'] == qb and qb is not None; v = nn(r['yds_rushed'])
                if T == 'Rush' and (pen or 'fumble' in low or (v is not None and abs(int(v) - d) > 1)): ok = False
                st.append([0] + b + [(f'Quarterback keeps it for {yl}. Touchdown.' if me else 'Punched in on the ground. Touchdown.' if yl <= 3 else f'Run for {yl}. Touchdown.') if T == 'Rushing Touchdown' else 'Kneel to center the ball.' if 'kneel' in low or low.startswith('team ') else 'No gain on the ground.' if d == 0 else f"{'Quarterback run' if me else 'Run'} loses {-d}." if d < 0 else f"{'Quarterback runs' if me else 'Run'} for {d}.", e])
            elif T == 'Penalty':
                if ' pass ' in low or ' run ' in low and 'no play' not in low: ok = False
                st.append([0] + b + [f"Flag. {'Up' if d > 0 else 'Back'} {abs(d)} yard{'s' if abs(d) != 1 else ''}." if d else 'Flag on the play.', e])
            elif T == 'Field Goal Good':
                m = re.search(r'(\d+) ?-?ya?r?d', low); v = nn(r['yds_fg']) or (m and int(m[1]))
                if not v: ok = False
                st.append([0] + b + [f'{int(v or 0)}-yard kick. Good.', e])
            else: ok = False
            prev = r
        if not ok: continue
        post = f.season_type == 'postseason'; mo = int(f.day[5:7]); h = int(gid) * 7919 % 10
        out.append(dict(id=f'g{gid}_{dr}', game=str(gid), wpa=float(sum(nn(r['wpa']) or 0 for r in L)), c='Neutral site' if post else HOMETOWN.get(f.homeTeamName) or TOWN[f.homeTeamName].split(',')[0], d=f.day, rd=f'Bowl season, {season}' if post else f'Week {int(f.week)}, {season}', off=name(off), de=name(other), diff=diff, q=q, ck=(st[0][2] or '') if q == 4 else '', yl=st[0][5], res='TD' if td else 'FG', p=int(post), col=1, sc='cold' if mo in (12, 1) and h < 4 else ['day', 'dusk', 'night'][h % 3], st=st))
    return out

# ---------- the three ----------
def title(x):
    ot, s, there = x['q'] > 4, secs(x['ck']), '' if x['c'] == 'Neutral site' else ' in ' + x['c']; w = 'Tied' if x['diff'] == 0 else f"Down {-x['diff']}"
    if ot: return f'Overtime{there}' if there else f"{x['yl']} Yards in Overtime"
    if x['yl'] >= 90: return f"{x['yl']} Yards to Go"
    if s is not None and s <= 60: return f"{w}, {s} Seconds Left"
    if s is not None and s <= 180: return f"{w}, {x['ck']} Left"
    return f"{x['yl']} Yards{there}" if there else f"{w}, {x['yl']} Yards Away"

def three(l, k, took):
    out = []
    for x in sorted(l, key=lambda x: -x['wpa']):
        n = sum(1 for s in x['st'] if s[0])
        if not 2 <= n <= 9 or len(x['st']) > 15 or x['id'] in took or x['game'] in {o['game'] for o in out}: continue
        if x['q'] == 4 and (secs(x['ck']) is None or secs(x['ck']) > 480): continue
        out.append(dict(x, n=n))
        if len(out) == k: break
    return out

def main():
    now = dt.date.fromisoformat(A.date) if A.date else dt.datetime.now(dt.timezone.utc).date(); wk = now - dt.timedelta(days=(now.weekday() - 1) % 7) # the Tuesday this challenge opens
    f = Path(A.out); old = json.loads(f.read_text()) if f.exists() else {}; used = old.get('used', []); d0, d1 = str(wk - dt.timedelta(days=7)), str(wk - dt.timedelta(days=1)); season = wk.year if wk.month >= 8 else wk.year - 1; out = dict(v=1, wk=str(wk), used=used)
    took = set(used) if old.get('wk') != str(wk) else set(used) - {x['src'] for k in ('pro', 'college') for x in old.get(k, {}).get('drives', []) if x.get('src')}
    for k, fn, first in (('pro', pro, 1999), ('college', college, 2014)):
        l = three(fn(season, d0, d1), 3, took); live = len(l); r = random.Random(f'{wk}{k}'); ys = list(range(first, season)); r.shuffle(ys)
        for i, y in enumerate(ys[:9]): # not enough real drives last week: older ones from about the same week, then from the middle of any season
            if len(l) >= 3: break
            m = (wk - dt.timedelta(days=8)).replace(year=y + (wk.month < 8)) if i < 4 and (wk.month >= 9 or wk.month == 1) else dt.date(y, 9, 12) + dt.timedelta(days=7 * r.randrange(11))
            l += three([x for x in fn(y, str(m), str(m + dt.timedelta(days=6))) if x['game'] not in {o['game'] for o in l}], 3 - len(l), took)
        if len(l) < 3: sys.exit(f'::error::only {len(l)} {k} drives found')
        D = []
        for i, x in enumerate(l):
            t = title(x); t = t if t not in [o['t'] for o in D] else f"{x['off']} at the End"
            D.append(dict(id=f"w{'c' if k == 'college' else 'p'}{str(wk).replace('-', '')}{i}", src=x['id'], t=t, wpa=round(x['wpa'], 3), **{q: x[q] for q in ('c', 'd', 'rd', 'off', 'de', 'diff', 'q', 'ck', 'yl', 'res', 'p', 'sc', 'n', 'st')}, **({'col': 1} if k == 'college' else {})))
        out[k] = dict(from_=d0, to=d1, live=live, drives=D); out['used'] = (out['used'] + [x['id'] for x in l if x['id'] not in out['used']])[-400:]
        for x in D: print(k, x['wpa'], '|', x['t'], '|', x['off'], 'v', x['de'], x['d'], x['rd'], 'diff', x['diff'], x['ck'], f"{x['yl']} yards", x['res'], x['n'], 'throws')
    f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps(out, separators=(',', ':')) + '\n'); print('wrote', f, f.stat().st_size, 'bytes, week', wk)

if __name__ == '__main__': main()
