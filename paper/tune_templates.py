"""Template settings tried for v3 (Paper A, Section 5, "Choice of template settings").
Usage: python tune_templates.py --data <Edwards folder>"""
import sys, numpy as np, pandas as pd
import _paths
DATADIR, OUTDIR = _paths.data_out()
import validate as vd, simulation_v3 as sim3, generate_parameters as gp
def morning(x):
    am=x[:,24:36].sum(1); return (am==0).mean(), (am>=16).mean()
K=15; files=gp.find_house_files(DATADIR); rows=[]
variants=[(0,0.05),(1,0.05),(2,0.05),(2,0.02),(2,0.01),(1,0.02)]
master=np.random.default_rng(31)
for h in sorted(gp.HOUSES):
    daily=gp.load_house(files[h]); idx=np.arange(365); train=(idx//7)%2==0
    tr5,te5,tri,tei=daily[train],daily[~train],idx[train],idx[~train]; te15=vd.to15(te5)
    Ps={b:sim3.fit_house(tr5,tri,template_h=b) for b in {v[0] for v in variants}}
    rng=np.random.default_rng(master.integers(1<<32)); doy=np.repeat(tei,K)
    rq,rm=morning(te15)
    for b,e in variants:
        simd=np.array([sim3.simulate_day(Ps[b],int(d%7),int(d),rng,eps=e) for d in doy])
        r=vd.metrics(te15,tei,simd,doy,daily.sum(1).max()); q,m16=morning(simd)
        r.update(quiet_err=abs(q-rq),quiet_sim=q,quiet_real=rq,v=f'h{b}_e{e}',house=h); rows.append(r)
df=pd.DataFrame(rows); cols=['ks_daily','mean_err','sd_err','prof_nrmse','peak_w1','ks_max','ks_active','ks_gap','month_err','p_extreme','quiet_err']
pd.set_option('display.width',250); pd.set_option('display.max_columns',20)
print(df.groupby('v')[cols].agg(lambda x: np.nanmedian(np.abs(x))).round(3))
print(df.groupby('v')[['quiet_sim','quiet_real']].mean().round(3))

df.to_csv(f'{OUTDIR}/template_tuning_by_house.csv', index=False)
