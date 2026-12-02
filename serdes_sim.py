"""
PAM4 SerDes link simulation (56 Gb/s)
=====================================

    random symbols -> PAM4 Tx -> lossy channel + noise -> CTLE -> FFE -> DFE

Shows how each equalizer re-opens the eye that the channel closed.
Run:  python serdes_sim.py      (plots are saved to ./results)
"""

from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import signal

# ---------------------------------------------------------------- parameters
BAUD = 28e9            # 28 GBaud x 2 bits/symbol (PAM4) = 56 Gb/s
SPS = 32               # samples per symbol (UI) -> lets us draw "analog" waveforms
FS = BAUD * SPS        # simulation sample rate
F_NYQ = BAUD / 2       # Nyquist frequency = 14 GHz
N_SYM = 20_000         # number of symbols to simulate
NOISE = 0.01           # Rx noise, volts RMS

CTLE_PEAKING_DB = 9    # how much the CTLE boosts high frequencies vs. DC
FFE_TAPS = 3           # 1 pre-cursor tap, main tap, 1 post-cursor tap
DFE_TAPS = 2           # cancels the first 2 post-cursors

LEVELS = np.array([-1, -1/3, 1/3, 1])      # the 4 PAM4 voltage levels
OUT = Path(__file__).parent / "results"
rng = np.random.default_rng(0)


# ---------------------------------------------------------------- step 1: Tx
def transmitter(n):
    """Random PAM4 symbols, each held for SPS samples (an ideal square waveform)."""
    symbols = rng.choice(LEVELS, n)
    return symbols, np.repeat(symbols, SPS)


# ---------------------------------------------------------------- step 2: channel
def channel(x):
    """A copper trace is a low-pass filter: it attenuates high frequencies.
    Model: an RC low-pass (pole at 3 GHz) + a package pole at 20 GHz."""
    b1, a1 = signal.butter(1, 3e9, fs=FS)
    b2, a2 = signal.butter(1, 20e9, fs=FS)
    return signal.lfilter(b2, a2, signal.lfilter(b1, a1, x))


# ---------------------------------------------------------------- step 3: CTLE
def ctle_coeffs(peaking_db):
    """Analog high-pass-ish boost: one zero, two poles.
         H(s) = (1 + s/wz) / ((1 + s/wp1)(1 + s/wp2))
    The zero (below Nyquist) makes the gain rise with frequency,
    the poles stop it from rising forever (which would amplify noise)."""
    fp1, fp2 = F_NYQ, 3 * F_NYQ
    fz = fp1 / 10 ** (peaking_db / 20)          # zero placed peaking_db below pole 1
    wz, wp1, wp2 = 2 * np.pi * np.array([fz, fp1, fp2])
    num = np.array([1 / wz, 1]) * (wz / wp1)    # scale: DC gain = -peaking, HF gain ~ 0 dB
    den = np.polymul([1 / wp1, 1], [1 / wp2, 1])
    return signal.bilinear(num, den, fs=FS)     # analog -> digital filter


def ctle(x):
    return signal.lfilter(*ctle_coeffs(CTLE_PEAKING_DB), x)


# ---------------------------------------------------------------- step 4: pulse response & cursors
def pulse_response(system):
    """Send ONE symbol (amplitude 1, length 1 UI) and see what comes out.
    In a perfect link it would stay 1 UI wide. In a real one it smears out."""
    x = np.zeros(40 * SPS)
    x[:SPS] = 1
    return system(x)


def get_cursors(p, n_pre=1, n_post=10):
    """Sample the pulse response once every UI, starting from its peak.
    cursor[0] = main cursor (the symbol itself)
    cursor[-1] = pre-cursor (leaks into the PREVIOUS symbol)
    cursor[1..] = post-cursors (leak into the NEXT symbols) -> this is ISI."""
    peak = int(np.argmax(p))
    idx = peak + SPS * np.arange(-n_pre, n_post + 1)
    return peak, p[idx]


# ---------------------------------------------------------------- step 5: FFE design
def design_ffe(c, n_pre=1):
    """FFE = FIR filter with taps spaced 1 UI apart.
    We choose taps so that (cursors * taps) ~ [0, 1, 0, 0, ...] except the first
    DFE_TAPS post-cursors, which we leave for the DFE (it removes them without
    amplifying noise). Solved with least squares."""
    n_out = len(c) + FFE_TAPS - 1
    H = np.zeros((n_out, FFE_TAPS))            # convolution matrix
    for k in range(FFE_TAPS):
        H[k:k + len(c), k] = c
    main = n_pre + 1                           # index of main cursor after convolution
    target = np.zeros(n_out)
    target[main] = c[n_pre]
    keep = np.ones(n_out, bool)
    keep[main + 1: main + 1 + DFE_TAPS] = False   # "don't care" rows -> DFE handles them
    taps, *_ = np.linalg.lstsq(H[keep], target[keep], rcond=None)
    return taps, H @ taps, main


def ffe(x, taps):
    """y[t] = tap0*x[t+1UI] + tap1*x[t] + tap2*x[t-1UI]  (tap0 cancels pre-cursor)."""
    y = np.zeros_like(x)
    for k, tap in enumerate(taps):
        y += tap * np.roll(x, (k - 1) * SPS)
    return y


# ---------------------------------------------------------------- step 6: DFE
def dfe(x, symbols, taps, phase):
    """DFE: once a symbol is decided, we KNOW how much it will leak into the next
    symbols (the post-cursors), so we just subtract it.
    Simplification: we use the true symbols as the 'decisions'. In real hardware
    the slicer's decisions are used - identical as long as there are no errors."""
    feedback = np.convolve(symbols, np.r_[0, taps])[:len(symbols)]
    fb_wave = np.repeat(feedback, SPS)
    shift = phase - SPS // 2                   # align each correction to its UI
    return x - np.roll(fb_wave, shift)


# ---------------------------------------------------------------- step 7: LMS adaptation
def lms_adapt(xs, symbols, target_gain, mu=0.5):
    """Learn the FFE + DFE taps automatically instead of computing them from the
    pulse response (real receivers don't know the channel in advance!).

    xs          : CTLE output sampled once per UI (at the sampling phase)
    symbols     : known training symbols (real links send a known pattern first)
    target_gain : the amplitude we want each symbol to have at the slicer

    Every UI:
        y     = FFE output - DFE feedback       (what the slicer sees)
        error = y - target_gain * symbol        (how wrong we are)
        taps  -= mu * error * input             (nudge each tap to reduce error^2)
    """
    c = np.zeros(FFE_TAPS)
    c[1] = 1.0                                 # start: FFE does nothing
    d = np.zeros(DFE_TAPS)                     # start: DFE does nothing
    history_c, history_d, errors = [], [], []
    for n in range(DFE_TAPS + 1, len(xs) - 1):
        x_vec = np.array([xs[n + 1], xs[n], xs[n - 1]])   # pre, main, post
        past = symbols[n - 1: n - 1 - DFE_TAPS: -1]       # last DFE_TAPS decisions
        y = c @ x_vec - d @ past
        e = y - target_gain * symbols[n]
        c -= mu * e * x_vec                    # gradient of e^2 w.r.t. c is 2*e*x
        d += mu * e * past                     # DFE enters with a minus sign
        history_c.append(c.copy())
        history_d.append(d.copy())
        errors.append(e)
    return c, d, np.array(history_c), np.array(history_d), np.array(errors)


# ---------------------------------------------------------------- metrics
def eye_height(x, symbols, phase):
    """Sample every UI at 'phase', then for each of the 3 eyes:
    height = (lowest sample of the upper level) - (highest sample of the lower level).
    Negative = eye closed = the receiver will make errors."""
    n = min(len(symbols), (len(x) - phase) // SPS)
    s = x[phase + SPS * np.arange(n)]
    skip = 100                                 # ignore filter start-up
    s, sym = s[skip:n - 50], symbols[skip:n - 50]
    return min(s[sym == hi].min() - s[sym == lo].max()
               for lo, hi in zip(LEVELS[:-1], LEVELS[1:]))


def plot_eye(ax, x, phase, title):
    """Cut the waveform into 2-UI slices centered on the sampling point and overlay them."""
    t = np.arange(2 * SPS) / SPS - 1
    for i in range(200, 1700):
        start = phase - SPS + i * SPS
        ax.plot(t, x[start:start + 2 * SPS], color="C0", alpha=0.03, lw=0.8)
    ax.axvline(0, color="red", ls="--", lw=0.8)
    ax.set_title(title)
    ax.set_xlabel("time [UI]")


# ---------------------------------------------------------------- main
def main():
    OUT.mkdir(exist_ok=True)

    symbols, tx = transmitter(N_SYM)
    rx = channel(tx) + rng.normal(0, NOISE, len(tx))
    after_ctle = ctle(rx)

    # cursors of channel+CTLE -> design FFE and DFE from them
    p_ch = pulse_response(channel)
    p_ctle = pulse_response(lambda v: ctle(channel(v)))
    peak, c = get_cursors(p_ctle)
    taps, combined, main_idx = design_ffe(c)
    after_ffe = ffe(after_ctle, taps)
    dfe_taps = combined[main_idx + 1: main_idx + 1 + DFE_TAPS]
    after_dfe = dfe(after_ffe, symbols, dfe_taps, peak)

    peak_ch = int(np.argmax(p_ch))
    stages = [("Rx input", rx, peak_ch), ("after CTLE", after_ctle, peak),
              ("after CTLE + FFE", after_ffe, peak), ("after CTLE + FFE + DFE", after_dfe, peak)]

    # ---- print results
    loss = 20 * np.log10(abs(signal.freqz(*signal.butter(1, 3e9, fs=FS), [F_NYQ], fs=FS)[1][0] *
                             signal.freqz(*signal.butter(1, 20e9, fs=FS), [F_NYQ], fs=FS)[1][0]))
    print(f"Channel loss at Nyquist ({F_NYQ/1e9:.0f} GHz): {loss:.1f} dB")
    print(f"FFE taps: {np.round(taps, 3)}   DFE taps: {np.round(dfe_taps, 3)}")
    print(f"{'stage':<26}worst eye height")
    for name, x, ph in stages:
        print(f"{name:<26}{1000 * eye_height(x, symbols, ph):7.1f} mV")

    # ---- plot 1: eye diagrams
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), sharey=True)
    for ax, (name, x, ph) in zip(axes, stages):
        plot_eye(ax, x, ph, f"{name}\neye: {1000*eye_height(x, symbols, ph):.0f} mV")
    axes[0].set_ylabel("amplitude [V]")
    fig.suptitle("56 Gb/s PAM4: each equalizer re-opens the eye")
    fig.tight_layout()
    fig.savefig(OUT / "eye_diagrams.png", dpi=130)

    # ---- plot 2: pulse response
    fig, ax = plt.subplots(figsize=(8, 4))
    t = np.arange(len(p_ch)) / SPS
    ax.plot(t, p_ch, label="channel only")
    ax.plot(t, p_ctle, label="channel + CTLE")
    k = np.arange(-1, len(c) - 1)
    ax.stem((peak + SPS * k) / SPS, c, linefmt="C1:", markerfmt="C1o", basefmt=" ",
            label="cursors (1 sample per UI)")
    ax.set_xlim(0, 15)
    ax.set_xlabel("time [UI]")
    ax.set_title("Pulse response: one symbol smears over many UIs (ISI)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "pulse_response.png", dpi=130)

    # ---- plot 3: frequency response
    f = np.linspace(1e8, 2 * BAUD, 1000)
    H_ch = (signal.freqz(*signal.butter(1, 3e9, fs=FS), f, fs=FS)[1] *
            signal.freqz(*signal.butter(1, 20e9, fs=FS), f, fs=FS)[1])
    H_ct = signal.freqz(*ctle_coeffs(CTLE_PEAKING_DB), f, fs=FS)[1]
    fig, ax = plt.subplots(figsize=(8, 4))
    for H, name in [(H_ch, "channel"), (H_ct, "CTLE"), (H_ch * H_ct, "channel x CTLE")]:
        ax.plot(f / 1e9, 20 * np.log10(abs(H)), label=name)
    ax.axvline(F_NYQ / 1e9, color="gray", ls=":", label="Nyquist")
    ax.set_xlabel("frequency [GHz]")
    ax.set_ylabel("gain [dB]")
    ax.set_title("CTLE boosts what the channel attenuates -> flatter response")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "frequency_response.png", dpi=130)
    # ---- step 7: LMS - learn the taps instead of computing them
    xs = after_ctle[peak + SPS * np.arange(N_SYM - 1)]
    c_lms, d_lms, hist_c, hist_d, err = lms_adapt(xs, symbols, target_gain=c[1])
    after_lms = dfe(ffe(after_ctle, c_lms), symbols, d_lms, peak)
    print("\nLMS adaptation (taps learned from data):")
    print(f"  FFE taps  LMS: {np.round(c_lms, 3)}   least-squares: {np.round(taps, 3)}")
    print(f"  DFE taps  LMS: {np.round(d_lms, 3)}   least-squares: {np.round(dfe_taps, 3)}")
    print(f"  eye with LMS taps: {1000 * eye_height(after_lms, symbols, peak):.1f} mV")

    # ---- plot 4: LMS convergence
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4))
    for k, name in enumerate(["FFE pre", "FFE main", "FFE post"]):
        ax1.plot(hist_c[:, k], label=name)
    for k in range(DFE_TAPS):
        ax1.plot(hist_d[:, k], ls="--", label=f"DFE {k + 1}")
    ax1.set_xlabel("symbol number")
    ax1.set_ylabel("tap value")
    ax1.set_title("LMS: taps start from 'do nothing' and converge")
    ax1.grid(alpha=0.3)
    ax1.legend()
    win = 200
    mse = np.convolve(err ** 2, np.ones(win) / win, mode="valid")
    ax2.semilogy(mse)
    ax2.set_xlabel("symbol number")
    ax2.set_ylabel("mean squared error")
    ax2.set_title("LMS: error drops as the equalizer learns")
    ax2.grid(alpha=0.3, which="both")
    fig.tight_layout()
    fig.savefig(OUT / "lms_convergence.png", dpi=130)

    print(f"plots saved in {OUT}")


if __name__ == "__main__":
    main()
