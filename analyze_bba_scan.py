import h5py
import matplotlib.pyplot as plt
import numpy as np
import os
import json
beta_model = json.load(open('beta_functions.json','r'))

folder = 'clean_data_bba'

bad_bpms = [157]

prefix = 'bba_sf2e'
ihcorr = 362
ivcorr = 208
isext = 88
k2nl_threshold = 10
bpm=148

# prefix = 'bba_sd1a'
# ihcorr = 177
# ivcorr = 196
# isext = 180
# k2nl_threshold = -10
# bpm=301

# prefix = 'bba_sd1e'
# ihcorr = 362
# ivcorr = 208
# isext = 89
# k2nl_threshold = -10
# bpm=148

# prefix = 'bba_sf2a'
# ihcorr = 177
# ivcorr = 196
# isext = 181
# k2nl_threshold = 10
# bpm=301


harmonic_number = 992
slope_cutoff=0.25
center_cutoff = 3

def circular_mean_std(phase: np.ndarray, axis: int = 0):
    mean_vector = np.nanmean(np.exp(1j * phase), axis=axis)
    circmean = np.angle(mean_vector)
    R = np.abs(mean_vector)
    circstd = np.sqrt(-2 * np.log(R))
    return circmean, circstd

def svd_clean(tbt, n_modes):
    """Clean a (BPMs, turns) matrix and preserve each BPM's mean orbit."""
    orbit = tbt.mean(axis=1, keepdims=True)
    u, s, vh = np.linalg.svd(tbt - orbit, full_matrices=False)
    cleaned = (u[:, :n_modes] * s[:n_modes]) @ vh[:n_modes]
    return cleaned + orbit

def dft(signal, frequency):
    return np.sum(signal*np.exp(-2.j*np.pi*np.arange(len(signal))*frequency))

def circular_diff(a, b):
    """Signed shortest angular distance from b to a, in [-π, π]."""
    TWOPI = 2*np.pi
    return (a - b + np.pi) % TWOPI - np.pi

def analyze(filename="data/tbt_BBA2_20261026_004336_0.h5"):
    print(filename)
    betx_model = beta_model['betx']
    bety_model = beta_model['bety']
    sbx = np.sqrt(beta_model['betx'])
    sby = np.sqrt(beta_model['bety'])
    myfile = h5py.File(filename, "r")
    h_tbt = myfile["H"][:,:-10]
    v_tbt = myfile["V"][:,:-10]
    # h_tbt = svd_clean(myfile["H"][:,:-10], n_modes=6)
    # v_tbt = svd_clean(myfile["V"][:,:-10], n_modes=6)
    frev = myfile['rf_freq'][()] / harmonic_number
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
    # fxy = h01/abs(v01)/2.
    fxy_abs = abs(h01)/abs(v01)/2.
    fxy_angle = -np.angle(h01) - 1.5*np.pi + np.angle(v01)
    fxy = fxy_abs*np.exp(1j*fxy_angle)

    # fyx = v10/abs(h10)/2.
    fyx_abs = abs(v10)/abs(h10)/2.
    fyx_angle = -np.angle(v10) - 1.5*np.pi + np.angle(h10)
    fyx = fyx_abs*np.exp(1j*fyx_angle)

    action_x_estimate = np.nanmean(abs(h10)**2) / 2.
    betx_est = abs(h10)**2 / action_x_estimate / 2. #* betx_model

    action_y_estimate = np.nanmean(abs(v01)**2) / 2.
    bety_est = abs(v01)**2 / action_y_estimate / 2. #* bety_model

    print()
    print(action_x_estimate, action_y_estimate)
    k0nl = myfile['hcorr_str'][ihcorr]
    k0sl = myfile['vcorr_str'][ivcorr]
    k2nl = myfile['sext_str'][isext]
    myfile.close()

    mux = np.angle(h10)
    muy = np.angle(v01)

    # def phase_advances(line, tune):
    #     next_line = np.roll(line, -1)
    #     next_line[-1] *= np.exp(2j * np.pi * tune)
    #     return np.angle(next_line * np.conj(line))
    
    # mux = phase_advances(h10, qx_ac)
    # muy = phase_advances(v01, qy_ac)

    return f, h_tbt, v_tbt, k0nl, k0sl, k2nl, fxy, fyx, mean_x, mean_y, betx_est, bety_est, mux, muy, h10, v01

def bba_analysis(bpm_pos, ios):
    n_bpm = ios.shape[1]
    slopes = []
    intercepts = []
    mask = []
    for ii in range(n_bpm):
        yy = ios[:, ii]
        xx = bpm_pos
        p = np.polyfit(xx, yy, deg=1)
        slopes.append(p[0])
        intercepts.append(p[1])

    max_slope = np.nanmax(np.abs(slopes))
    mask = np.abs(slopes) > slope_cutoff * max_slope
    # for p0,p1 in zip(slopes, intercepts):
    #     if abs(p0) < slope_cutoff*max_slope:
    #         mask.append(False)
    # for p0,p1 in zip(slopes, intercepts):
    #     if not abs(p0) < slope_cutoff*max_slope:
    #         mask.append(True)
    #         #ax.plot(xp, p1+xp*p0, 'k')

    intercepts = np.array(intercepts)
    mask = np.array(mask)
    slopes = np.array(slopes)
    centers_masked = -intercepts[mask]/slopes[mask]
    centers = -intercepts/slopes

    slope_rejections = np.sum(~mask)
    for b in bad_bpms:
        mask[b]=False
    center_rejections = 0
    mean = np.nanmean(centers_masked)
    std = np.nanstd(centers_masked)
    # for ii in range(len(centers)):
    #     if abs(centers[ii] - mean) > center_cutoff * std:
    #         mask[ii]=False
    #         center_rejections += 1
    print('Rejections', slope_rejections, center_rejections)
    fig = plt.figure()
    ax = fig.add_subplot(111)
    xp = np.array([min(bpm_pos), max(bpm_pos)])
    max_slope = np.max(np.abs(slopes[mask]))
    for p0,p1,mm in zip(slopes, intercepts, mask):
        if not mm:
            ax.plot(xp, p1+xp*p0, 'r')
    for p0,p1,mm in zip(slopes, intercepts, mask):
        if mm:
            ax.plot(xp, p1+xp*p0, 'k')


    for jj in range(len(bpm_pos)):
        yy = ios[jj]
        xx = bpm_pos[jj]
        ax.plot(np.ones_like(yy)*xx, yy, '.')

    print(f"BBA estimate: {np.mean(centers[mask]):.2f} +- {np.std(centers[mask])/(np.sqrt(len(centers[mask]))):.2f} μm")
    return slopes, intercepts, mask, centers, ax, fig

#frev = find_frev('data/tbt_BBA2_20261026_004336_0.h5')
#frev = 355215.66088334855
#bpm = 181

files = [ff for ff in os.listdir(folder) if prefix in ff]

fyx_data = {"up": {}, "down": {}}
f_data = {"up": {}, "down": {}}
fxy_data = {"up": {}, "down": {}}
k2nl_data = {"up": {}, "down": {}}
k0sl_data = {"up": {}, "down": {}}
x_co_data = {"up": {}, "down": {}}
y_co_data = {"up": {}, "down": {}}

k2nl_data = {"up": {}, "down": {}}
k0nl_data = {"up": {}, "down": {}}
betx_data = {"up": {}, "down": {}}
bety_data = {"up": {}, "down": {}}
mux_data = {"up": {}, "down": {}}
muy_data = {"up": {}, "down": {}}
h10_data = {"up": {}, "down": {}}
v01_data = {"up": {}, "down": {}}

tbt_data_h = []
tbt_data_v = []
for ff in files:
    f, h_tbt, v_tbt, k0nl, k0sl, k2nl, fxy, fyx, x_co, y_co, betx, bety, mux, muy, h10, v01 = analyze(filename=f"{folder}/{ff}")
    tbt_data_h.append(h_tbt)
    tbt_data_v.append(v_tbt)
    k0sl_str = str(round(k0sl*1e6))
    k0nl_str = str(round(k0nl*1e6))
    k0str = k0nl_str + ',' + k0sl_str
    print(k0nl_str, k0sl_str, k2nl)
    for xx in ['up', 'down']:
        if k0str not in k0nl_data[xx]:
            k0nl_data[xx][k0str] = []
            k2nl_data[xx][k0str] = []
            betx_data[xx][k0str] = []
            bety_data[xx][k0str] = []
            mux_data[xx][k0str] = []
            muy_data[xx][k0str] = []
            h10_data[xx][k0str] = []
            v01_data[xx][k0str] = []
            x_co_data[xx][k0str] = []
            k0sl_data[xx][k0str] = []
            f_data[xx][k0str] = []
            fyx_data[xx][k0str] = []
            fxy_data[xx][k0str] = []
            y_co_data[xx][k0str] = []

    if k2nl > k2nl_threshold:
        xx = "up"
    else:
        xx = "down"

    k0sl_data[xx][k0str].append(k0sl)
    k2nl_data[xx][k0str].append(k2nl)
    f_data[xx][k0str].append(f)
    fyx_data[xx][k0str].append(fyx)
    fxy_data[xx][k0str].append(fxy)
    x_co_data[xx][k0str].append(x_co)
    y_co_data[xx][k0str].append(y_co)

    k0nl_data[xx][k0str].append(k0nl)
    betx_data[xx][k0str].append(betx)
    bety_data[xx][k0str].append(bety)
    mux_data[xx][k0str].append(mux)
    muy_data[xx][k0str].append(muy)
    h10_data[xx][k0str].append(h10)
    v01_data[xx][k0str].append(v01)



k0_strings = k0nl_data['up'].keys()
new_k0_strings = []
for ss in k0_strings:
    if len(k2nl_data["up"][ss]) == 0 or len(k2nl_data["down"][ss]) == 0:
        print(f"{ss} was not found for both up and down")
        continue
    elif ss == '-27,31':
        continue
    else:
        new_k0_strings.append(ss)
n_bpm = 320
N0 = len(new_k0_strings)
#k0nl_array = np.array(list(map(float, k0nl_strings)))

sbetx_up        = np.zeros([N0, n_bpm],dtype=complex)
sbety_up        = np.zeros([N0, n_bpm],dtype=complex)
x_pos           = np.zeros([N0])
betx_up         = np.zeros([N0, n_bpm],dtype=complex)
betx_down       = np.zeros([N0, n_bpm],dtype=complex)
betx_delta_real = np.zeros([N0, n_bpm])
betx_delta_imag = np.zeros([N0, n_bpm])
bety_up         = np.zeros([N0, n_bpm],dtype=complex)
bety_down       = np.zeros([N0, n_bpm],dtype=complex)
bety_delta_real = np.zeros([N0, n_bpm])
bety_delta_imag = np.zeros([N0, n_bpm])
mux_up          = np.zeros([N0, n_bpm])
mux_down        = np.zeros([N0, n_bpm])
mux_delta       = np.zeros([N0, n_bpm])
muy_up          = np.zeros([N0, n_bpm])
muy_down        = np.zeros([N0, n_bpm])
muy_delta       = np.zeros([N0, n_bpm])
h10_up          = np.zeros([N0, n_bpm],dtype=complex)
h10_down        = np.zeros([N0, n_bpm],dtype=complex)
h10_delta       = np.zeros([N0, n_bpm])
v01_up          = np.zeros([N0, n_bpm],dtype=complex)
v01_down        = np.zeros([N0, n_bpm],dtype=complex)
v01_delta       = np.zeros([N0, n_bpm])

fxy1_up         = np.zeros([N0, n_bpm],dtype=complex)
fxy1_down       = np.zeros([N0, n_bpm],dtype=complex)
fxy1_delta_real = np.zeros([N0, n_bpm])
fxy1_delta_imag = np.zeros([N0, n_bpm])
f1_up           = np.zeros([N0, n_bpm],dtype=complex)
f1_down         = np.zeros([N0, n_bpm],dtype=complex)
f1_delta        = np.zeros([N0, n_bpm])
fyx1_up         = np.zeros([N0, n_bpm],dtype=complex)
fyx1_down       = np.zeros([N0, n_bpm],dtype=complex)
fyx1_delta_real = np.zeros([N0, n_bpm])
fyx1_delta_imag = np.zeros([N0, n_bpm])
y_pos           = np.zeros([N0])

for jj, ss in enumerate(new_k0_strings):
    # fyx1_up[jj] = 0.5*(fyx_data["up"][ss][0] + fyx_data["up"][ss][1])
    # fyx1_down[jj] = 0.5*(fyx_data["down"][ss][0] + fyx_data["down"][ss][1])
    fyx1_up[jj] = fyx_data["up"][ss][0]
    fyx1_down[jj] = fyx_data["down"][ss][0]
    fyx1_delta_imag[jj] = (fyx1_up[jj] - fyx1_down[jj]).imag
    fyx1_delta_real[jj] = (fyx1_up[jj] - fyx1_down[jj]).real

    fxy1_up[jj] = fxy_data["up"][ss][0]
    fxy1_down[jj] = fxy_data["down"][ss][0]
    #fxy1_delta[jj] = fxy1_up[jj].imag - fxy1_down[jj].imag
    fxy1_delta_imag[jj] = (fxy1_up[jj] - fxy1_down[jj]).imag
    fxy1_delta_real[jj] = (fxy1_up[jj] - fxy1_down[jj]).real

    f1_up[jj] = f_data["up"][ss][0]
    f1_down[jj] = f_data["down"][ss][0]
    f1_delta[jj] = f1_up[jj].real - f1_down[jj].real

    y_pos[jj] = 0.5*(y_co_data["up"][ss][0][bpm] + y_co_data["down"][ss][0][bpm])* 1e6
    #y_pos[jj] = k0sl_array[jj]

 #for jj, ss in enumerate(k0_strings):
    betx_up[jj] = betx_data["up"][ss][0]
    betx_down[jj] = betx_data["down"][ss][0]
    betx_delta_real[jj] = (betx_up[jj] - betx_down[jj]).real
    betx_delta_imag[jj] = (bety_up[jj] - bety_down[jj]).imag
    # betx_delta_real[jj] = (betx_up[jj] - betx_down[jj]).real
    # betx_delta_imag[jj] = (betx_up[jj] - betx_down[jj]).imag

    bety_up[jj] = bety_data["up"][ss][0]
    bety_down[jj] = bety_data["down"][ss][0]
    bety_delta_real[jj] = (bety_up[jj] - bety_down[jj]).real
    bety_delta_imag[jj] = (bety_up[jj] - bety_down[jj]).imag

    mux_up[jj] = mux_data["up"][ss][0]
    mux_down[jj] = mux_data["down"][ss][0]
    mux_delta[jj] = circular_diff(mux_up[jj], mux_down[jj])

    muy_up[jj] = muy_data["up"][ss][0]
    muy_down[jj] = muy_data["down"][ss][0]
    muy_delta[jj] = circular_diff(muy_up[jj], muy_down[jj])


    #x_pos[jj] = 0.5*(x_co_data["up"][ss][0][bpm])* 1e6
    x_pos[jj] = 0.5*(x_co_data["up"][ss][0][bpm] + x_co_data["down"][ss][0][bpm])* 1e6

base = np.arange(0,320,10)
bpm_mask = np.array(sorted(list(base) + list(base+1) + list(base+2) + list(base+3) + list(base+4) + list(base+5) + list(base+6) + list(base+7) + list(base+8) + list(base+9)))
libera_mask = np.array(sorted(list(base) + list(base+1) + list(base+3) + list(base+6) + list(base+8) + list(base+9)))
spark_mask = np.array(sorted(list(base+2) + list(base+4) + list(base+5) + list(base+7)))
my_mask = bpm_mask#np.array(sorted(list(base)))
print('Horizontal')
slopes, intercepts, mask1, centers1, ax1, fig1 = bba_analysis(x_pos, betx_delta_real[:, my_mask] - np.mean(betx_delta_real[:, my_mask], axis=1)[:,None] )
slopes, intercepts, mask2, centers2, ax2, fig2 = bba_analysis(x_pos, circular_diff(mux_delta[:, my_mask], circular_mean_std(mux_delta[:, my_mask], axis=1)[0][:,None]))
slopes, intercepts, mask3, centers3, ax3, fig3 = bba_analysis(x_pos, bety_delta_real[:, my_mask] - np.mean(bety_delta_real[:, my_mask], axis=1)[:,None] )
slopes, intercepts, mask4, centers4, ax4, fig4 = bba_analysis(x_pos, circular_diff(muy_delta[:, my_mask], circular_mean_std(muy_delta[:, my_mask], axis=1)[0][:,None]))
#slopes, intercepts, mask4, centers4, ax4, fig4 = bba_analysis(x_pos, h10_delta[:, my_mask])
print('Vertical')
slopes, intercepts, mask5, centers3, ax5, fig5 = bba_analysis(y_pos, fyx1_delta_real[:, my_mask])
slopes, intercepts, mask6, centers4, ax6, fig6 = bba_analysis(y_pos, fyx1_delta_imag[:, my_mask])
slopes, intercepts, mask7, centers5, ax7, fig7 = bba_analysis(y_pos, fxy1_delta_real[:, my_mask])
slopes, intercepts, mask8, centers6, ax8, fig8 = bba_analysis(y_pos, fxy1_delta_imag[:, my_mask])
#slopes, intercepts, mask6, centers6, ax3, fig3 = bba_analysis(y_pos, f1_delta[:, my_mask])

# xp = np.array([min(y_pos), max(y_pos)])
# max_slope = np.max(np.abs(slopes))
# for p0,p1,mm in zip(slopes, intercepts, mask):
#     if not mm:
#         ax.plot(xp, p1+xp*p0, 'r')
# for p0,p1,mm in zip(slopes, intercepts, mask):
#     if mm:
#         ax.plot(xp, p1+xp*p0, 'k')
# 
# 
# for jj in range(len(k0sl_strings)):
#     yy = fyx1_delta[jj]
#     xx = y_pos[jj]
#     ax.plot(np.ones_like(yy)*xx, yy, '.')

# ax1.set_ylabel("Δ V(1,0)/H(1,0)")
# ax1.set_xlabel("BPM vertical position [μm]")
# ax1.set_title('V. BBA: BPM2-C21 to SF2A-C21')
fig1.tight_layout()


ss = new_k0_strings[0]
#ss = '5,31'
dreal = fyx_data["up"][ss][0].real - fyx_data["down"][ss][0].real
dimag = fyx_data["up"][ss][0].imag - fyx_data["down"][ss][0].imag
plt.figure()
plt.plot(dreal)
plt.plot(dimag)
plt.plot((np.abs(dreal)**2 + np.abs(dimag)**2)**0.5)
dreal = fxy_data["up"][ss][0].real - fxy_data["down"][ss][0].real
dimag = fxy_data["up"][ss][0].imag - fxy_data["down"][ss][0].imag
plt.figure()
plt.plot(dreal)
plt.plot(dimag)
plt.plot((np.abs(dreal)**2 + np.abs(dimag)**2)**0.5)
plt.show()
