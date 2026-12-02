import h5py
import matplotlib.pyplot as plt
import numpy as np
import os
import json

def circular_diff(a, b):
    """Signed shortest angular distance from b to a, in [-π, π]."""
    TWOPI = 2*np.pi
    return (a - b + np.pi) % TWOPI - np.pi

def dft(signal, frequency):
    return np.sum(signal*np.exp(-2.j*np.pi*np.arange(len(signal))*frequency))

def circular_mean_std(phase: np.ndarray, axis: int = 0):
    mean_vector = np.nanmean(np.exp(1j * phase), axis=axis)
    circmean = np.angle(mean_vector)
    R = np.abs(mean_vector)
    circstd = np.sqrt(-2 * np.log(R))
    return circmean, circstd

beta_model = json.load(open('beta_functions.json','r'))
mu_model = json.load(open('mu_model.json','r'))
filename = 'clean_data_bba/tbt_bba_sf2a_20261130_125013_0.h5'

bpm_to_shift = 157
nturns = 0

harmonic_number=992
betx_model = beta_model['betx']
bety_model = beta_model['bety']
sbx = np.sqrt(beta_model['betx'])
sby = np.sqrt(beta_model['bety'])
myfile = h5py.File(filename, "r")

h_tbt = myfile["H"][:,10:-10]
v_tbt = myfile["V"][:,10:-10]

h_tbt[bpm_to_shift, :] = myfile["H"][bpm_to_shift,10+nturns:-10+nturns]
v_tbt[bpm_to_shift, :] = myfile["V"][bpm_to_shift,10+nturns:-10+nturns]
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

# angle1 = np.angle(h10[0])
# h10 *= np.exp(-1.j*angle1)
# v10 *= np.exp(-1.j*angle1)
# angle2 = np.angle(v01[0])
# h01 *= np.exp(-1.j*angle2)
# v01 *= np.exp(-1.j*angle2)

myfile.close()

mux = np.angle(h10)
muy = np.angle(v01)

mux_model = np.array(mu_model['mux']) - mu_model['mux'][0]
muy_model = np.array(mu_model['muy']) - mu_model['muy'][0]

mean_x, _ = circular_mean_std(circular_diff(np.unwrap(mux), mux_model))
mux -= mean_x
mean_y, _ = circular_mean_std(circular_diff(np.unwrap(muy), muy_model))
muy -= mean_y
plt.plot(circular_diff(np.unwrap(mux), mux_model))
plt.plot(circular_diff(np.unwrap(muy), muy_model))
plt.show()