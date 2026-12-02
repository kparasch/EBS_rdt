import h5py
import matplotlib.pyplot as plt
import numpy as np
import json
import os
import at

ring = at.load_lattice('../betamodel.mat', use='betamodel')
prefix = 'bba_sf2e'
folder = 'clean_data_bba'
harmonic_number = 992

tol = 1e-12
def dft(signal, frequency):
    return np.sum(signal*np.exp(-2.j*np.pi*np.arange(len(signal))*frequency))


def analyze(filename="data/tbt_BBA2_20261026_004336_0.h5"):
    print(filename)
    myfile = h5py.File(filename, "r")

    frev = myfile['rf_freq'][()] / harmonic_number
    qx_ac = myfile["h_freq"][()]/frev
    qy_ac = myfile["v_freq"][()]/frev

    print(myfile, qx_ac, qy_ac)


    k0nl = myfile['hcorr_str'][()]
    k0sl = myfile['vcorr_str'][()]
    k2nl = myfile['sext_str'][()]
    myfile.close()
    return k0nl, k0sl, k2nl


files = [ff for ff in os.listdir(folder) if prefix in ff]

k0nl, k0sl, k2nl = analyze(filename=f"{folder}/{files[0]}")
nfiles = len(files)

K0NL = np.zeros([nfiles, len(k0nl)])
K0SL = np.zeros([nfiles, len(k0sl)])
K2NL = np.zeros([nfiles, len(k2nl)])
for ii, ff in enumerate(files):
    K0NL[ii], K0SL[ii], K2NL[ii] = analyze(filename=f"{folder}/{ff}")

for ii, std in enumerate(np.std(K0NL, axis=0)):
    if std > tol:
        print(f"HCORR change of {ii} : {std}")
        ihcorr = ii

for ii, std in enumerate(np.std(K0SL, axis=0)):
    if std > tol:
        print(f"VCORR change of {ii} : {std}")
        ivcorr = ii
for ii, std in enumerate(np.std(K2NL, axis=0)):
    if std > tol:
        print(f"Sext change of {ii} : {std}, min: {np.min(K2NL[:,ii]):.2f}, max: {np.max(K2NL[:,ii]):.2f}")
        isext = ii
sextupole_device = ring[ring.get_refpts('S[DFJI]*')[isext]].Device
a,b,c =  sextupole_device.split('/')
sextupole_type = b[-3:]+c[-1]
cell = c[1:3]
sext_to_bpm = {
    'sd1a': '-02',
    'sf2a': '-02',
    'sd1b': '-03',
    'sd1d': '-08',
    'sf2e': '-09',
    'sd1e': '-09',
}
print(f"Sextupole: {sextupole_device}")

BPM_name = f'BPM_C{cell}{sext_to_bpm[sextupole_type]}'
print(BPM_name)
for ibpm, index  in enumerate(ring.get_refpts('BPM*')):
    if ring[index].FamName == BPM_name:
        print(f"BPM is {ibpm}")
#print(ring.get_refpts('S[DFJI]*')[isext])