import numpy as np
import pickle

import myokit

def simulate_w_period(model, period, resample=True):
    p=myokit.Protocol()
    p.schedule(1, 10, 1, period, 10)
    s = myokit.Simulation(model, p)
    T = p.characteristic_time()
    d = s.run(T)
    t=np.array(d.time())
    t2 = T-period # time of last impulse
    i2 = np.where(t>t2)[0][0] # index of last impulse
    tt, V = t[i2:]-t2, np.array(d['membrane.v'][i2:])
    if resample:
        t_res = np.arange(-100, 900)
        V_res = np.interp(t_res, tt, V, left=V.min())
        return t_res+100, V_res
    else:
        return tt, V

m, _, _ = myokit.load('cell_models/ToRORd_dynCl_epi.mmt'); name = 'ToRORd_dynCl_epi'
period_range = [285, 300, 315, 330, 350, 370, 400, 440, 500, 700, 1000, 1150, 1300, 1500, 1800, 2100, 2500, 3100, 4000, 5000, 6500, 8000, 10000]
# period_range = np.unique(np.interp(np.arange(len(period_range), step=0.2), np.arange(len(period_range)), period_range).astype(int))

myo = []
for period in period_range:
    print(f'Simulating with period {period} ms')
    for kr in np.logspace(np.log10(0.01),np.log10(0.5), 10):
        for kb in np.logspace(np.log10(0.01),np.log10(0.5), 10):

            m.get('IKr.GKr_b').set_rhs(kr)
            m.get('IKb.GKb_b').set_rhs(kb)

            t, V = simulate_w_period(m, period)
            myo.append(V)
myo = np.array(myo)

with open('data/tt_epi_torord_man1010.pkl', 'wb') as f:
    pickle.dump((myo, period_range), f)


