import h5py
import matplotlib.pyplot as plt
import numpy as np
import json
from pathlib import Path


beta_model = json.load(open('beta_functions.json','r'))
SBX = np.sqrt(beta_model['betx'])
SBY = np.sqrt(beta_model['bety'])

# filename="data/tbt_BBA2_20261026_005028_0.h5"
bpm = 10 #ID
bpm2 = 4 #SPARK
nn = int(1e7)
frev = 355215.66088334855
nans_to_drop = 10

folder = Path("data/")
files = (p for p in folder.iterdir() if p.is_file())
latest = max(files, key=lambda p: p.stat().st_mtime_ns, default=None)
filename = "data/" + latest.name if latest else None

if latest is None:
    raise Exception(f"No file found to load in {folder} .")


def dft(signal, frequency):
    return np.sum(signal*np.exp(-2.j*np.pi*np.arange(len(signal))*frequency))


myfile = h5py.File(filename, "r")
h_tbt = myfile["H"][:,:-nans_to_drop]
v_tbt = myfile["V"][:,:-nans_to_drop]
x_co = np.mean(h_tbt, axis=1)
y_co = np.mean(v_tbt, axis=1)
h_tbt = (h_tbt - x_co[:, None])/SBX[:, None]
v_tbt = (v_tbt - y_co[:, None])/SBY[:, None]

print(f"{filename}: h_amp = {myfile['h_amp'][()]:.3f}, v_amp = {myfile['v_amp'][()]:.3f}")

qx = myfile["h_freq"][()]/frev
qy = myfile["v_freq"][()]/frev
n_bpm = h_tbt.shape[0]
print(f"{filename}: {qx=:.5f}, {qy=:.5f}")

mask = sorted(list(np.arange(32)*10) + list(np.arange(32)*10+9))

fig, axes = plt.subplots(
    2, 3,
    figsize=(15, 6),
    gridspec_kw={"width_ratios": [1, 2, 2]},
    layout="constrained",
)



ax1 = axes[0,0]
ax2 = axes[1,0]
ax1.plot(np.arange(len(h_tbt[bpm]))/1000, h_tbt[bpm]*1e3*SBX[bpm], label='H')
ax1.plot(np.arange(len(v_tbt[bpm]))/1000, v_tbt[bpm]*1e3*SBY[bpm], '--', label='V')
ax1.set_xlabel("1000 Turn")
ax1.set_ylabel("Hor., Ver. [mm]")
ax1.legend()



ax21 = axes[0,1]
ax22 = axes[1,1]
fftx1 = np.fft.rfft(h_tbt[bpm], n=nn)
ffty1 = np.fft.rfft(v_tbt[bpm], n=nn)
rfreq = np.fft.rfftfreq(nn)
maxy = np.max(np.abs(fftx1))
maxyy = np.max(np.abs(ffty1))
lineH_text = ["Qx", "Qx-Qy", "2Qx", "3Qx", "4Qx", "5Qx", "6Qx", "7Qx", "9Qx", "Qy", "2Qy", "3Qy", "4Qy", "5Qy", "Qx+Qy", "Qx-2*Qy", "2*Qx-Qy", "3*Qx-Qy"]
lineH_x = [qx, qy-qx, 2*qx, 1-(3*qx), 1-(4*qx), 1-(5*qx), 6*qx-1, 7*qx-1, 2-9*qx, qy, 1-2*qy, 3*qy-1, 4*qy-1, 2-(5*qy),1-qx-qy, 1+(qx-2*qy), 2*qx-qy, 3*qx-qy]
for xx, text in zip(lineH_x, lineH_text):
    ax21.axvline(xx, c='k', ls='--')
    ax22.axvline(xx, c='k', ls='--')
    ax21.text(xx, maxy, text, rotation="vertical")

ax22.axvline(qx, c='k', ls='--')
ax22.text(qx, maxyy, "Qx",rotation='vertical')
ax22.axvline(qy, c='k', ls='--')
ax22.text(qy, maxyy, "Qy",rotation='vertical')
ax21.plot(rfreq, abs(fftx1),'C0')
ax22.plot(rfreq, abs(ffty1),'C0')
ax21.set_yscale("log")
ax22.set_yscale("log")
ax21.set_ylim(1e-4, 1e2)
ax22.set_ylim(1e-4, 1e2)

ax21.set_xlabel("Tune")
ax21.set_ylabel("Horizontal")
ax22.set_ylabel("Vertical")
ax22.set_xlabel("Tune")


ax31 = axes[0,2]
ax32 = axes[1,2]
fftx2 = np.fft.rfft(h_tbt[bpm2], n=nn)
ffty2 = np.fft.rfft(v_tbt[bpm2], n=nn)
rfreq = np.fft.rfftfreq(nn)
maxy = np.max(np.abs(fftx2))
maxyy = np.max(np.abs(ffty2))
lineH_text = ["Qx", "Qx-Qy", "2Qx", "3Qx", "4Qx", "5Qx", "6Qx", "7Qx", "9Qx", "Qy", "2Qy", "3Qy", "4Qy", "5Qy", "Qx+Qy", "Qx-2*Qy", "2*Qx-Qy", "3*Qx-Qy"]
lineH_x = [qx, qy-qx, 2*qx, 1-(3*qx), 1-(4*qx), 1-(5*qx), 6*qx-1, 7*qx-1, 2-9*qx, qy, 1-2*qy, 3*qy-1, 4*qy-1, 2-(5*qy),1-qx-qy, 1+(qx-2*qy), 2*qx-qy, 3*qx-qy]
for xx, text in zip(lineH_x, lineH_text):
    ax31.axvline(xx, c='k', ls='--')
    ax32.axvline(xx, c='k', ls='--')
    ax31.text(xx, maxy, text, rotation="vertical")
ax32.axvline(qx, c='k', ls='--')
ax32.text(qx, maxyy, "Qx",rotation='vertical')
ax32.axvline(qy, c='k', ls='--')
ax32.text(qy, maxyy, "Qy",rotation='vertical')

ax31.plot(rfreq, abs(fftx2),'C0')
ax32.plot(rfreq, abs(ffty2),'C0')
ax31.set_yscale("log")
ax32.set_yscale("log")
ax31.set_ylim(1e-5, 1e2)
ax32.set_ylim(1e-5, 1e2)

ax31.set_xlabel("Tune")
ax31.set_ylabel("Horizontal")
ax32.set_ylabel("Vertical")
ax32.set_xlabel("Tune")


ax21.set_title('ID BPM')
ax31.set_title('SPARK BPM')


max_x_ampl = np.max(np.abs(h_tbt[bpm]*1e3*SBX[bpm]))
max_y_ampl = np.max(np.abs(v_tbt[bpm]*1e3*SBY[bpm]))
max_x_norm_ampl = np.max(np.abs(h_tbt[bpm]))
max_y_norm_ampl = np.max(np.abs(v_tbt[bpm]))
print(f"Max ampl. @ ID is H: {max_x_ampl:.3f} mm, V: {max_y_ampl:.3f} mm")

print(f"Max norm. ampl. @ ID is H: {1e3*max_x_norm_ampl:.3f} (/1000) m^(1/2), V: {1e3*max_y_norm_ampl:.3f} (/1000) m^(1/2)")

h10 = np.array([dft(h_tbt[ii], qx) for ii in range(n_bpm)])
h01 = np.array([dft(h_tbt[ii], qy) for ii in range(n_bpm)])
v10 = np.array([dft(v_tbt[ii], qx) for ii in range(n_bpm)])
v01 = np.array([dft(v_tbt[ii], qy) for ii in range(n_bpm)])

f = 0.5 * np.sqrt(abs(h01)*abs(v10)/abs(h10)/abs(v01))
fxy = abs(h01)/abs(v01)/2.
fyx = abs(v10)/abs(h10)/2.
ax2.plot(np.arange(n_bpm), f, label='F')
ax2.plot(np.arange(n_bpm), fxy, '--', label='Fxy')
ax2.plot(np.arange(n_bpm), fyx, ':', label='Fyx')

print(f"  F: mean: {np.mean(f):.4f} std: {np.std(f):.4f}")
print(f"Fxy: mean: {np.mean(fxy):.4f} std: {np.std(fxy):.4f}")
print(f"Fyx: mean: {np.mean(fxy):.4f} std: {np.std(fyx):.4f}")

ax2.set_ylabel('Coupling RDTs')
ax2.set_xlabel('BPM')
ax2.legend()
plt.show()
