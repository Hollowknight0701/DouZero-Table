import numpy as np, wave,json
from pathlib import Path
out=Path(__file__).resolve().parents[1]/'src/table/audio'
sr=22050
def save(path,a):
    with wave.open(str(path),'wb') as w:
        w.setparams((1,2,sr,0,'NONE',''))
        w.writeframes((np.clip(a,-1,1)*32766).astype('<i2').tobytes())
# Original 16-bar instrumental. All notes and percussion synthesized offline.
rng=np.random.default_rng(1281)
beat=sr*60/108
N=round(64*beat)
mix=np.zeros(N)
def put(pos,a):
    j=round(pos*beat)%N
    m=min(len(a),N-j);mix[j:j+m]+=a[:m]
    if m<len(a):mix[:len(a)-m]+=a[m:]
def play(pos,n,dur,vol,mode=0):
    t=np.arange(round(dur*beat))/sr
    f=440*2**((n-69)/12)
    ph=2*np.pi*f*t
    env=np.minimum(1,t/.005)*np.minimum(1,(t[-1]-t)/.042)
    if mode==0:
        a=(np.sin(ph+.24*np.sin(2*ph)*np.exp(-10*t))+.39*np.sin(ph*2.002)*np.exp(-6*t)+.18*np.sin(ph*3.004)*np.exp(-10*t)+.08*np.sin(ph*5)*np.exp(-23*t))*np.exp(-4.3*t)
        a+=.04*rng.normal(size=len(t))*np.exp(-110*t)
    elif mode==1:
        a=(np.sin(ph)+.24*np.sin(ph*2)+.09*np.sin(ph*3))*np.exp(-3.9*t)
    elif mode==2:
        a=(np.sin(ph+.075*np.sin(31*t))+.2*np.sin(ph*2))*np.minimum(1,13*t)*np.exp(-2.2*t)
    else:
        a=(np.sin(ph)+.32*np.sin(ph*2.7))*np.exp(-24*t)
    put(pos,a*vol*env)
melody=[
[74,76,79,0,81,79,76,0],[74,0,71,74,0,0,69,71],
[72,76,0,79,76,74,72,0],[69,0,0,71,74,0,0,0],
[74,76,79,81,83,0,81,79],[76,0,74,71,74,0,0,0],
[69,71,74,0,76,74,71,69],[67,0,0,0,0,0,0,0],
[79,0,83,81,79,76,0,74],[76,0,0,79,81,0,83,0],
[84,83,81,79,76,0,72,0],[74,0,0,0,0,69,71,74],
[79,0,76,74,71,0,69,0],[72,74,76,79,76,0,72,0],
[74,0,71,69,67,69,71,74],[67,0,0,0,0,0,0,0]]
chords=[(43,59,62,67),(40,55,59,64),(36,55,60,64),(38,54,57,62)]
for i,bar in enumerate(melody):
    p=i*4
    root,*c=chords[[0,1,2,3,0,1,3,0,0,1,2,3,0,2,3,0][i]]
    for j in [0,2]:
        play(p+j,root+(7 if j==2 else 0),1.4,.31,1)
        for k,n in enumerate(c):play(p+j+1+k*.035,n,.64,.078)
        play(p+j+.54,90,.16,.053,3)
        r=rng.normal(size=2100)
        put(p+j+1.54,np.diff(r)*.025*np.exp(-np.arange(2099)/560))
    for j,n in enumerate(bar):
        if not n:continue
        pos=p+.5*j+.047*(j%2)
        play(pos,n,1.3 if j==7 or not bar[j+1] else .55,(.225 if j%2==0 else .174),2 if i in (8,9,10,11) else 0)
    if i in (3,7,15):
        for j,n in enumerate([62,64,67,69]):play(p+2.25+j*.38,n,.76,.14)
mix+=.12*np.roll(mix,int(beat*.75))+.065*np.roll(mix,int(beat*1.52))
save(out/'table.wav',.82*mix/abs(mix).max())
print('music',N/sr)
