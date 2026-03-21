# OFDM Transceiver on ADALM-Pluto SDRs

**UCLA ECE 132A Lab 4 (Winter 2026)**

A complete OFDM transceiver in Python for ADALM-Pluto SDRs, developed across three stages: software simulation, single-SDR loopback, and two-SDR over-the-air at 915 MHz. Schmidl–Cox timing synchronization and Moose CFO estimation with brute-force ambiguity resolution handle the ±25 ppm oscillator mismatch between the two independent Pluto units.

## Project Structure

```
├── lab4_OFDM_test.py       # Stage 1: software testbed (NumPy simulation, no hardware)
├── lab4_OFDM_LB.py         # Stage 2: single-SDR loopback (TX and RX on same Pluto)
├── lab4_OFDM_TwoOTA.py     # Stage 3: two-SDR over-the-air link
├── ece132a.py               # Shared SDR helpers (remoteRF wrappers)
├── latest_plots/            # Plots from the most recent run (overwritten each run)
│   ├── ofdm_frame_sync.pdf
│   ├── ofdm_cfo_comparison.pdf
│   ├── ofdm_psd.pdf
│   ├── ofdm_channel_est.pdf
│   └── ofdm_equalized.pdf
└── results/
    ├── results.csv          # Per-run metrics (timestamp, SER, CFO, PAPR, SC metric)
    └── all_plots/           # Archived plots from every run (one subfolder per run)
```

## Requirements

- Python 3.9+
- NumPy, SciPy, Matplotlib
- `remoteRF` (UCLA RemoteRF platform client)
- Two ADALM-Pluto SDRs accessible via RemoteRF tokens


## Testing

### Stage 1 — Software Testbed

```bash
python lab4_OFDM_test.py
```

### Stage 2 — Single-SDR Loopback

Set your RemoteRF token in the script before running:

```python
token = "your_token"
```

```bash
python lab4_OFDM_LB.py
```

### Stage 3 — Two-SDR Over-the-Air

Set your RemoteRF tokens in the script before running:

```python
tx_token = "your_tx_token"
rx_token = "your_rx_token"
```

```bash
python lab4_OFDM_TwoOTA.py
```

Each run saves plots to `latest_plots/` and archives them to `results/all_plots/<timestamp>/`, and appends a row to `results/results.csv`.

## Results

Over 40 OTA runs with two Pluto units (25 ppm oscillator tolerance at 915 MHz):

| Metric | Mean | Std. Dev. |
|--------|------|-----------|
| SER (36 good runs) | 4.98% | 2.48% |
| 95% CI on mean SER | ±0.81% | — |
| CFO estimate | −975.9 Hz | 17.5 Hz |
| PAPR | 9.71 dB | 0.31 dB |
| Schmidl–Cox metric | 0.62 | 0.08 |

Best run: SER = 0.10%. 4 of 40 runs failed (~75% SER) due to incorrect CFO ambiguity branch selection.
