# PAM4 SerDes Link Simulation (56 Gb/s)

A Python model of a high-speed serial link that shows how receiver equalization recovers a signal destroyed by a lossy channel.

```
random PAM4 symbols → Tx → lossy channel + noise → CTLE → FFE → DFE → eye
```

| Stage | Worst eye height |
|---|---|
| Rx input (15.3 dB loss @ 14 GHz) | −830 mV (closed) |
| after CTLE (9 dB peaking) | −118 mV (closed) |
| after CTLE + 3-tap FFE | +29 mV (open) |
| after CTLE + FFE + 2-tap DFE | +121 mV (open) |

![eyes](results/eye_diagrams.png)

## What's modeled
- **Tx:** 28 GBaud PAM4 (4 levels, 2 bits/symbol), 32 samples per UI
- **Channel:** two-pole low-pass (3 GHz + 20 GHz) → 15.3 dB insertion loss at Nyquist, long post-cursor tail
- **CTLE:** 1 zero / 2 poles, adjustable peaking, discretized with the bilinear transform
- **FFE:** 3-tap T-spaced FIR (1 pre, 1 main, 1 post), taps solved by least squares from the pulse-response cursors
- **DFE:** 2 taps, set to the residual post-cursors after the FFE
- **LMS adaptation:** FFE + DFE taps learned from a training sequence starting from "do nothing"; converges in ~10k symbols to the same taps as the least-squares design (eye 114 mV vs. 121 mV)
- **Analysis:** pulse response and cursors, frequency response, eye diagrams, eye height per stage, LMS convergence

![lms](results/lms_convergence.png)

## Run
```bash
pip install -r requirements.txt
python serdes_sim.py
```
Plots are saved to `results/`. Try changing `CTLE_PEAKING_DB`, `NOISE`, `FFE_TAPS`, `DFE_TAPS` at the top of the file.

## Validation
`python validate.py` checks the model against theory:
- ideal channel → eye = 666.7 mV (exact PAM4 level spacing)
- channel loss at Nyquist and RC tail decay match the analytic formulas
- eye height predicted from cursors (peak-distortion analysis) matches the time-domain simulation within 0.2 mV after equalization (147.0 vs. 147.1 mV)
- LMS and least-squares taps agree within 0.003

## Simplifications
- DFE feedback uses the transmitted symbols (equivalent to error-free decisions, so no error propagation)
- Sampling phase is fixed at the pulse-response peak (no CDR)
- Channel is an analytic low-pass, not a measured S-parameter file
