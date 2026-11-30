from tango import AttributeProxy, DeviceProxy
import h5py
import time
import datetime
import argparse
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("--prefix", nargs="?", type=str, default='BBA')
parser.add_argument("--N", nargs="?", type=int, default=2)
args = parser.parse_args()

prefix = args.prefix
N = args.N

HTBT = AttributeProxy('srdiag/bpm/all/All_TBT_HPosition')
VTBT = AttributeProxy('srdiag/bpm/all/All_TBT_VPosition')
TBT_SUM = AttributeProxy('srdiag/bpm/all/All_TBT_Sum')
TBT_buffer_size = AttributeProxy('srdiag/bpm/all/TBT_BufSize')
SHAKER_H_AMP = AttributeProxy('srdiag/wave/shaker-c26-blowup-h/Amplitude')
SHAKER_H_FREQ = AttributeProxy('srdiag/wave/shaker-c26-blowup-h/Frequency')
SHAKER_V_AMP = AttributeProxy('srdiag/wave/shaker-c26-blowup-v2/Amplitude')
SHAKER_V_FREQ = AttributeProxy('srdiag/wave/shaker-c26-blowup-v2/Frequency')
TriggerCounter = AttributeProxy('srdiag/bpm/all/TBT_TriggerCounter')
SHAKER_H = DeviceProxy('srdiag/wave/shaker-c26-blowup-h')
SHAKER_V = DeviceProxy('srdiag/wave/shaker-c26-blowup-v2')
CURRENT = AttributeProxy('srdiag/beam-current/total/Current')
SEXT = DeviceProxy('srmag/m-s/all')
OCT = DeviceProxy('srmag/m-o/all')
SEXT_corr = AttributeProxy('srmag/m-s/all/CorrectionStrengths')
SEXT_str = AttributeProxy('srmag/m-s/all/Strengths')
OCT_corr = AttributeProxy('srmag/m-o/all/CorrectionStrengths')
OCT_str = AttributeProxy('srmag/m-o/all/Strengths')
# VCORR = AttributeProxy('srmag/vst-sd1/c19-e/Strength')
# HCORR = AttributeProxy('srmag/hst-sf2/c23-e/Strength')
# ONESEXT = AttributeProxy('srmag/m-sf2/c21-a/Strength')

RFFREQ = AttributeProxy('sy/ms/1/Frequency')
BPM_DEV = DeviceProxy('srdiag/bpm/aclock')

HCORR_str = AttributeProxy('srmag/hst/all/Strengths')
VCORR_str = AttributeProxy('srmag/vst/all/Strengths')
SKEW_str = AttributeProxy('srmag/sqp/all/Strengths')

SHAKER_H.On()
SHAKER_V.On()
print("Shakers are on!")
time.sleep(1.5)
trig_before = TriggerCounter.read().value

for ii in range(N):
    print(ii)
    BPM_DEV.ForcedOneShot()
    time.sleep(2)
    trig=TriggerCounter.read().value
    if trig == trig_before:
        print(f"WARNING WARNING WARNING, {trig=}, {trig_before=}")
        print(f"Try again")
        BPM_DEV.ForcedOneShot()
        time.sleep(2)
    print()


    h_amp = SHAKER_H_AMP.read().value
    h_freq = SHAKER_H_FREQ.read().value
    v_amp = SHAKER_V_AMP.read().value
    v_freq = SHAKER_V_FREQ.read().value
    trig = TriggerCounter.read().value
    rf_freq = RFFREQ.read().value
    tbt_h = HTBT.read().value
    tbt_v = VTBT.read().value
    #sext_strength = SEXT.Strengths
    current = CURRENT.read().value
    tbt_buf = TBT_buffer_size.read().value
    n_bpm = int(len(tbt_h)/tbt_buf)
    #h_corr = HCORR.read().w_value
    #v_corr = VCORR.read().w_value
    #sextupole = ONESEXT.read().w_value
    sext_corr = SEXT_corr.read().w_value
    sext_str = SEXT_str.read().value
    oct_corr = OCT_corr.read().w_value
    oct_str = OCT_str.read().w_value
    skew_str = SKEW_str.read().w_value
    hcorr_str = HCORR_str.read().w_value
    vcorr_str = VCORR_str.read().w_value
    tbt_s = TBT_SUM.read().value

    tbt_s = tbt_s.reshape(n_bpm, tbt_buf)
    tbt_h = tbt_h.reshape(n_bpm, tbt_buf)
    tbt_v = tbt_v.reshape(n_bpm, tbt_buf)

    print(np.std(hcorr_str), np.std(vcorr_str), np.std(skew_str), np.std(sext_str), np.std(oct_str), rf_freq)
    #print(h_corr, v_corr, sextupole)
    print(f"Shape of arrays: {tbt_s.shape}, {tbt_h.shape}, {tbt_v.shape}")
    print(f"Horizontal shaker amp: {h_amp}, {h_freq}")
    print(f"Vertical shaker amp: {v_amp}, {v_freq}")
    print(f"Trigger Counter: {trig}")
    print(f"Buffer size: {tbt_buf}")
    print(f"Current: {current}")

    if trig == trig_before:
        print(f"WARNING WARNING WARNING, {trig=}, {trig_before=}")
        print(f"WARNING WARNING WARNING, {trig=}, {trig_before=}")
        print(f"WARNING WARNING WARNING, {trig=}, {trig_before=}")
        print(f"WARNING WARNING WARNING, {trig=}, {trig_before=}")
        print(f"WARNING WARNING WARNING, {trig=}, {trig_before=}")
    print()

    timestamp = datetime.datetime.now().timestamp()
    time_str = datetime.datetime.fromtimestamp(timestamp).strftime("%Y%m%d_%H%M%S")
    with h5py.File(f'data/tbt_{prefix}_{time_str}_{ii}.h5','w') as f:
        f.create_dataset("H", data=tbt_h, dtype="f8")
        f.create_dataset("V", data=tbt_v, dtype="f8")
        f.create_dataset("S", data=tbt_s, dtype="f8")
        f.create_dataset("TBT_buffer_size", data=tbt_buf, dtype="f8")
        f.create_dataset("h_amp", data=h_amp, dtype="f8")
        f.create_dataset("v_amp", data=v_amp, dtype="f8")
        f.create_dataset("h_freq", data=h_freq, dtype="f8")
        f.create_dataset("v_freq", data=v_freq, dtype="f8")
        f.create_dataset("rf_freq", data=rf_freq, dtype="f8")
        f.create_dataset("trigger_counter", data=trig, dtype="f8")
        f.create_dataset("current", data=current, dtype="f8")
        f.create_dataset("sext_str", data=sext_str, dtype="f8")
        f.create_dataset("sext_corr", data=sext_corr, dtype="f8")
        f.create_dataset("oct_str", data=oct_str, dtype="f8")
        f.create_dataset("oct_corr", data=oct_corr, dtype="f8")
        f.create_dataset("hcorr_str", data=hcorr_str, dtype="f8")
        f.create_dataset("vcorr_str", data=vcorr_str, dtype="f8")
        f.create_dataset("skew_str", data=skew_str, dtype="f8")

        # f.create_dataset("h_corr", data=h_corr, dtype="f8")
        # f.create_dataset("v_corr", data=v_corr, dtype="f8")
        # f.create_dataset("sextupole", data=sextupole, dtype="f8")

SHAKER_H.Off()
SHAKER_V.Off()
print("Shakers are off!")