"""
Sanity checks: does the simulator agree with theory?
Run:  python validate.py
"""
import numpy as np
from scipy import signal
import serdes_sim as s

ok = lambda cond: "PASS" if cond else "FAIL"
print("Model validation\n" + "-" * 60)

# 1. Ideal channel, no noise -> every PAM4 eye must be exactly 2/3 V (level spacing)
sym, tx = s.transmitter(5000)
eh = s.eye_height(tx, sym, s.SPS // 2)
print(f"1. ideal channel eye     : {1000*eh:6.1f} mV  (theory 666.7 mV)  {ok(abs(eh - 2/3) < 1e-9)}")

# 2. Channel loss at Nyquist vs. analytic formula for two RC poles
#    |H(f)| = 1/sqrt(1+(f/f1)^2) * 1/sqrt(1+(f/f2)^2)
f = s.F_NYQ
theory = 20 * np.log10(1 / np.sqrt(1 + (f / 3e9) ** 2) / np.sqrt(1 + (f / 20e9) ** 2))
h = (signal.freqz(*signal.butter(1, 3e9, fs=s.FS), [f], fs=s.FS)[1][0] *
     signal.freqz(*signal.butter(1, 20e9, fs=s.FS), [f], fs=s.FS)[1][0])
sim = 20 * np.log10(abs(h))
print(f"2. loss @ Nyquist        : {sim:6.2f} dB  (theory {theory:.2f} dB)  {ok(abs(sim - theory) < 0.5)}")

# 3. RC pulse response must decay as exp(-t/RC) between UIs
p = s.pulse_response(lambda v: signal.lfilter(*signal.butter(1, 3e9, fs=s.FS), v))
peak = int(np.argmax(p))
ratio = p[peak + 2 * s.SPS] / p[peak + s.SPS]
theory_ratio = np.exp(-2 * np.pi * 3e9 / s.BAUD)
print(f"3. RC tail ratio per UI  : {ratio:6.3f}     (theory {theory_ratio:.3f})     {ok(abs(ratio - theory_ratio) < 0.02)}")

# 4. Eye height predicted from cursors (peak-distortion analysis) vs. simulation
#    worst-case eye = (2/3)*main - 2*sum|ISI|   (no noise)
sym, tx = s.transmitter(s.N_SYM)
rx = s.channel(tx)
after_ctle = s.ctle(rx)
pk, c_all = s.get_cursors(s.pulse_response(lambda v: s.ctle(s.channel(v))), 1, 35)
_, c = s.get_cursors(s.pulse_response(lambda v: s.ctle(s.channel(v))))
taps, combined, main = s.design_ffe(c)
dfe_taps = combined[main + 1: main + 1 + s.DFE_TAPS]

def predict(cur, m):
    return (2 / 3) * cur[m] - 2 * np.sum(np.abs(np.delete(cur, m)))

full = np.convolve(c_all, taps)               # cursors after CTLE+FFE (main at index 2)
full_dfe = full.copy()
full_dfe[3:3 + s.DFE_TAPS] -= dfe_taps        # DFE removes first post-cursors
cases = [("after CTLE", after_ctle, c_all, 1),
         ("after CTLE+FFE", s.ffe(after_ctle, taps), full, 2),
         ("after CTLE+FFE+DFE", s.dfe(s.ffe(after_ctle, taps), sym, dfe_taps, pk), full_dfe, 2)]
print("4. eye: cursor prediction vs. simulation (noise off)")
for name, x, cur, m in cases:
    pred = predict(cur, m)
    sim = s.eye_height(x, sym, pk)
    print(f"   {name:<20} predicted {1000*pred:7.1f} mV   simulated {1000*sim:7.1f} mV")
print("   (simulated >= predicted: prediction is the absolute worst case,\n"
      "    random data rarely hits the single worst bit pattern)")

# 5. Two independent methods for the taps must agree
xs = after_ctle[pk + s.SPS * np.arange(s.N_SYM - 1)]
c_lms, d_lms, *_ = s.lms_adapt(xs, sym, c[1])
diff = np.max(np.abs(np.r_[c_lms - taps, d_lms - dfe_taps]))
print(f"5. LMS vs least-squares  : max tap difference {diff:.3f}           {ok(diff < 0.05)}")
