import h5py
import matplotlib.pyplot as plt
import numpy as np
import nafflib
import os
import json
beta_model = json.load(open('beta_functions.json','r'))

prefix = 'BBA2'
folder = 'data'
ihcorr = 177
ivcorr = 196
isext = 180
k2nl_threshold = 15.5
def find_frev(filename):
    myfile = h5py.File(filename, "r")
    h_tbt = myfile["H"][:,:-10]
    #v_tbt = myfile["V"][:,:-10]
    h_freq = myfile["h_freq"][()]
    #v_freq = myfile["v_freq"][()]
    myfile.close()
    n_bpm = h_tbt.shape[0]
    qx = np.zeros(n_bpm)
    for ii in range(n_bpm):
        qx[ii] = nafflib.tune(h_tbt[ii]-np.mean(h_tbt[ii]))
        print(ii, qx[ii])
    print(np.mean(qx), np.std(qx))
    qx_ac = np.mean(qx)
    frev = h_freq/qx_ac
    return frev

def dft(signal, frequency):
    return np.sum(signal*np.exp(-2.j*np.pi*np.arange(len(signal))*frequency))


def analyze(filename="data/tbt_BBA2_20261026_004336_0.h5", frev=1):
    print(filename)
    betx_model = np.sqrt(beta_model['betx'])
    bety_model = np.sqrt(beta_model['bety'])
    sbx = np.sqrt(beta_model['betx'])
    sby = np.sqrt(beta_model['bety'])
    myfile = h5py.File(filename, "r")
    h_tbt = myfile["H"][:,:-10]
    v_tbt = myfile["V"][:,:-10]
    qx_ac = myfile["h_freq"][()]/frev
    qy_ac = myfile["v_freq"][()]/frev
    n_bpm = h_tbt.shape[0]
    h10 = np.array([dft((h_tbt[ii] - np.mean(h_tbt[ii]))/sbx[ii], qx_ac) for ii in range(n_bpm)])
    h01 = np.array([dft((h_tbt[ii] - np.mean(h_tbt[ii]))/sbx[ii], qy_ac) for ii in range(n_bpm)])
    v10 = np.array([dft((v_tbt[ii] - np.mean(v_tbt[ii]))/sby[ii], qx_ac) for ii in range(n_bpm)])
    v01 = np.array([dft((v_tbt[ii] - np.mean(v_tbt[ii]))/sby[ii], qy_ac) for ii in range(n_bpm)])

    angle1 = np.angle(h10[0])
    h10 *= np.exp(-1.j*angle1)
    v10 *= np.exp(-1.j*angle1)
    angle2 = np.angle(v01[0])
    h01 *= np.exp(-1.j*angle2)
    v01 *= np.exp(-1.j*angle2)

    mean_x = np.mean(h_tbt, axis=1)
    mean_y = np.mean(v_tbt, axis=1)
    f = 0.5 * np.sqrt(abs(h01)*abs(v10)/abs(h10)/abs(v01))
    fxy = abs(h01)/abs(v01)/2.
    fyx = v10/abs(h10)/2.

    action_x_estimate = np.nanmean(h10**2/betx_model) / 2.
    betx_est = h10**2 / action_x_estimate / 2.

    action_y_estimate = np.nanmean(v01**2/bety_model) / 2.
    bety_est = v01**2 / action_y_estimate / 2.

    k0sl = myfile['vcorr_str'][ivcorr]
    k2nl = myfile['sext_str'][isext]
    myfile.close()
    return f, k0sl, k2nl, fxy, fyx, mean_x, mean_y, betx_est, bety_est

#frev = find_frev('data/tbt_BBA2_20261026_004336_0.h5')
frev = 355215.66088334855
bpm = 181

files = [ff for ff in os.listdir(folder) if prefix in ff]

fyx_data = {"up": {}, "down": {}}
f_data = {"up": {}, "down": {}}
betx_data = {"up": {}, "down": {}}
bety_data = {"up": {}, "down": {}}
fxy_data = {"up": {}, "down": {}}
k2nl_data = {"up": {}, "down": {}}
k0sl_data = {"up": {}, "down": {}}
x_co_data = {"up": {}, "down": {}}
y_co_data = {"up": {}, "down": {}}

for ff in files:
    f, k0sl, k2nl, fxy, fyx, x_co, y_co, betx, bety = analyze(filename=f"data/{ff}", frev=frev)
    k0sl_str = str(round(k0sl*1e6))
    if k0sl_str not in k0sl_data["up"]:
        k0sl_data["up"][k0sl_str] = []
        k2nl_data["up"][k0sl_str] = []
        f_data["up"][k0sl_str] = []
        fyx_data["up"][k0sl_str] = []
        fxy_data["up"][k0sl_str] = []
        betx_data["up"][k0sl_str] = []
        bety_data["up"][k0sl_str] = []
        x_co_data["up"][k0sl_str] = []
        y_co_data["up"][k0sl_str] = []
    if k0sl_str not in k0sl_data["down"]:
        k0sl_data["down"][k0sl_str] = []
        k2nl_data["down"][k0sl_str] = []
        f_data["down"][k0sl_str] = []
        fyx_data["down"][k0sl_str] = []
        fxy_data["down"][k0sl_str] = []
        x_co_data["down"][k0sl_str] = []
        y_co_data["down"][k0sl_str] = []
        betx_data["down"][k0sl_str] = []
        bety_data["down"][k0sl_str] = []

    if k2nl > k2nl_threshold:
        k0sl_data["up"][k0sl_str].append(k0sl)
        k2nl_data["up"][k0sl_str].append(k2nl)
        f_data["up"][k0sl_str].append(f)
        fyx_data["up"][k0sl_str].append(fyx)
        fxy_data["up"][k0sl_str].append(fxy)
        x_co_data["up"][k0sl_str].append(x_co)
        y_co_data["up"][k0sl_str].append(y_co)
    else:
        k0sl_data["down"][k0sl_str].append(k0sl)
        k2nl_data["down"][k0sl_str].append(k2nl)
        f_data["down"][k0sl_str].append(f)
        fyx_data["down"][k0sl_str].append(fyx)
        fxy_data["down"][k0sl_str].append(fxy)
        x_co_data["down"][k0sl_str].append(x_co)
        y_co_data["down"][k0sl_str].append(y_co)


k0sl_strings = k0sl_data['up'].keys()
k0sl_array = np.array(list(map(float, k0sl_strings)))
n_bpm = 320
fxy1_up = np.zeros([len(k0sl_array), n_bpm],dtype=complex)
fxy1_down = np.zeros([len(k0sl_array), n_bpm],dtype=complex)
fxy1_delta = np.zeros([len(k0sl_array), n_bpm])
f1_up = np.zeros([len(k0sl_array), n_bpm],dtype=complex)
f1_down = np.zeros([len(k0sl_array), n_bpm],dtype=complex)
f1_delta = np.zeros([len(k0sl_array), n_bpm])
fyx1_up = np.zeros([len(k0sl_array), n_bpm],dtype=complex)
fyx1_down = np.zeros([len(k0sl_array), n_bpm],dtype=complex)
fyx1_delta = np.zeros([len(k0sl_array), n_bpm])
y_pos = np.zeros([len(k0sl_array)])

for jj, ss in enumerate(k0sl_strings):
    # fyx1_up[jj] = 0.5*(fyx_data["up"][ss][0] + fyx_data["up"][ss][1])
    # fyx1_down[jj] = 0.5*(fyx_data["down"][ss][0] + fyx_data["down"][ss][1])
    fyx1_up[jj] = fyx_data["up"][ss][0]
    fyx1_down[jj] = fyx_data["down"][ss][0]
    fyx1_delta[jj] = (fyx1_up[jj] - fyx1_down[jj]).imag

    fxy1_up[jj] = fxy_data["up"][ss][0]
    fxy1_down[jj] = fxy_data["down"][ss][0]
    fxy1_delta[jj] = fxy1_up[jj].imag - fxy1_down[jj].imag

    f1_up[jj] = f_data["up"][ss][0]
    f1_down[jj] = f_data["down"][ss][0]
    f1_delta[jj] = f1_up[jj].imag - f1_down[jj].imag

    y_pos[jj] = 0.5*(y_co_data["up"][ss][0][bpm] + y_co_data["down"][ss][0][bpm])* 1e6

fyx1_delta = np.array(fyx1_delta)
fxy1_delta = np.array(fxy1_delta)
f1_delta = np.array(f1_delta)
fig = plt.figure()
ax = fig.add_subplot(111)

slopes = []
intercepts = []
xp = np.array([min(y_pos), max(y_pos)])
for ii in range(n_bpm):
    yy = fyx1_delta[:, ii]
    xx = y_pos
    p = np.polyfit(xx, yy, deg=1)
    slopes.append(p[0])
    intercepts.append(p[1])

max_slope = np.max(np.abs(slopes))
for p0,p1 in zip(slopes, intercepts):
    if abs(p0) < 0.25*max_slope:
        ax.plot(xp, p1+xp*p0, 'r')
for p0,p1 in zip(slopes, intercepts):
    if not abs(p0) < 0.25*max_slope:
        ax.plot(xp, p1+xp*p0, 'k')


for jj in range(len(k0sl_strings)):
    yy = fyx1_delta[jj]
    xx = y_pos[jj]
    ax.plot(np.ones_like(yy)*xx, yy, '.')

ax.set_ylabel("Δ V(1,0)/H(1,0)")
ax.set_xlabel("BPM vertical position [μm]")
ax.set_title('V. BBA: BPM2-C21 to SF2A-C21')
fig.tight_layout()
plt.show()
