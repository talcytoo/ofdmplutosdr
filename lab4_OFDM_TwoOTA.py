import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
from remoteRF.drivers.adalm_pluto import *
import ece132a
import os
import csv
import shutil
from datetime import datetime

N = 256
alpha = 0.25
Na = int(np.floor(N / 2 * (1 - alpha)))
Nu = 2 * Na + 1
Nsc = N - Nu
Np = 30
M_psk = 4
nSym = 1000
N_train = 2
N_guard = N

fs = 1e6
tx_carrier_freq = 915e6
rx_carrier_freq = 915e6
tx_rf_bw = fs
rx_rf_bw = fs
tx_gain_dB = -10
rx_gain_dB = 40
rx_agc_mode = "manual"
rx_buffer_size = 2**16
tx_cyclic_buffer = True

tx_token = "UqkTD83Eo6c"
rx_token = "K4V9J6f7zcE"

base_dir = os.path.dirname(os.path.abspath(__file__))
run_timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
plot_dir = os.path.join(base_dir, "latest_plots")
os.makedirs(plot_dir, exist_ok=True)
results_dir = os.path.join(base_dir, "results")
os.makedirs(results_dir, exist_ok=True)
archive_plot_dir = os.path.join(results_dir, "all_plots", run_timestamp)
os.makedirs(archive_plot_dir, exist_ok=True)
results_csv = os.path.join(results_dir, "results.csv")
psk_constellation = np.exp(1j * 2 * np.pi * np.arange(M_psk) / M_psk)
data_indices = np.random.randint(0, M_psk, size=nSym)
data_symbols = psk_constellation[data_indices]
r = nSym % Nu

if r != 0:
    data_symbols = data_symbols[:nSym - r]
    data_indices = data_indices[:nSym - r]
    nSym = len(data_symbols)

Nbl = nSym // Nu

np.random.seed(42)
train_indices = np.random.randint(0, M_psk, size=Nu)
train_symbols = psk_constellation[train_indices]
np.random.seed()

ci_par = data_symbols.reshape(Nu, Nbl, order='F')
data_ofdm  = ece132a.ofdm_modulate(ci_par, N, Na, Np)
train_ofdm = ece132a.ofdm_modulate(train_symbols, N, Na, Np)
training_block = np.tile(train_ofdm.flatten(), N_train)
data_block = data_ofdm.flatten(order='F')
tx_frame = np.concatenate([training_block, data_block])
tx_frame = np.concatenate([tx_frame, np.zeros(N_guard)])
tx_signal = tx_frame / np.max(np.abs(tx_frame)) * (2**14)

sdr_tx = adi.Pluto(token=tx_token)
sdr_tx.sample_rate = int(fs)
sdr_tx.tx_destroy_buffer()
sdr_tx.tx_rf_bandwidth = int(tx_rf_bw)
sdr_tx.tx_lo = int(tx_carrier_freq)
sdr_tx.tx_hardwaregain_chan0 = tx_gain_dB
sdr_tx.tx_cyclic_buffer = tx_cyclic_buffer
sdr_tx.tx(tx_signal)

sdr_rx = adi.Pluto(token=rx_token)
sdr_rx.sample_rate = int(fs)
sdr_rx.rx_destroy_buffer()
sdr_rx.rx_lo = int(rx_carrier_freq)
sdr_rx.rx_rf_bandwidth = int(rx_rf_bw)
sdr_rx.rx_buffer_size = int(rx_buffer_size)
sdr_rx.gain_control_mode_chan0 = rx_agc_mode
sdr_rx.rx_hardwaregain_chan0 = rx_gain_dB

sdr_rx.rx_destroy_buffer()
_ = sdr_rx.rx()
rx_signal = sdr_rx.rx()

sym_len   = N + Np
frame_len = (N_train + Nbl) * sym_len
conj_prod = np.conj(rx_signal[:-sym_len]) * rx_signal[sym_len:]
cs_P = np.concatenate([[0], np.cumsum(conj_prod)])
max_d = len(rx_signal) - 2 * sym_len + 1
P_sc = cs_P[sym_len:sym_len + max_d] - cs_P[:max_d]
eng = np.abs(rx_signal) ** 2
cs_R = np.concatenate([[0], np.cumsum(eng)])
R_sc = cs_R[2*sym_len:2*sym_len + max_d] - cs_R[sym_len:sym_len + max_d]

M_sc = np.abs(P_sc)**2 / (R_sc**2 + 1e-10)
M_sc_search = M_sc.copy()
while True:
    start_idx = int(np.argmax(M_sc_search))
    if start_idx + frame_len <= len(rx_signal):
        break
    M_sc_search[start_idx] = 0

rx_frame = rx_signal[start_idx : start_idx + frame_len]
moose_base = np.angle(P_sc[start_idx]) * fs / (2 * np.pi * sym_len)
cfo_wrap = fs / sym_len
k_max = int(np.ceil(25e-6 * tx_carrier_freq / cfo_wrap)) + 1
best_cfo = moose_base
best_metric = np.inf

for k in range(-k_max, k_max + 1):
    cfo_candidate = moose_base + k * cfo_wrap
    m = ece132a.demod_with_cfo(rx_frame, cfo_candidate, N, Na, Np, Nu,
                               N_train, Nbl, train_symbols, psk_constellation, fs)
    if m < best_metric:
        best_metric = m
        best_cfo    = cfo_candidate



n_vec = np.arange(len(rx_frame))
rx_frame_corr = rx_frame * np.exp(-1j * 2 * np.pi * best_cfo * n_vec / fs)
rx_train_time = rx_frame_corr[Np : Np + N]
rx_train_freq = np.fft.fft(rx_train_time) / N
data_start = N_train * sym_len
rx_data_ser = rx_frame_corr[data_start:data_start + Nbl * sym_len]
n_rx_blocks = min(len(rx_data_ser) // sym_len, Nbl)
rx_data_ser = rx_data_ser[:n_rx_blocks * sym_len]
rx_blocks = rx_data_ser.reshape(sym_len, n_rx_blocks, order='F')
rx_no_cp = rx_blocks[Np:, :]
rx_freq = np.fft.fft(rx_no_cp, axis=0) / N
train_useful = np.concatenate([rx_train_freq[:Na + 1], rx_train_freq[N - Na:]])

data_extracted = np.vstack([rx_freq[:Na + 1, :], rx_freq[N - Na:, :]])
H_est = train_useful / train_symbols
equalized = data_extracted / H_est[:, np.newaxis]
rx_equalized = equalized.flatten(order='F')
rx_non_equalized = data_extracted.flatten(order='F')

detected = ece132a.min_dist_detection(rx_equalized, psk_constellation)

n_det = min(len(detected), len(data_symbols))
error_rate = ece132a.calc_error_rate(detected[:n_det], data_symbols[:n_det])

peak_pwr = np.max(np.abs(tx_frame)) ** 2
avg_pwr = np.mean(np.abs(tx_frame) ** 2)
papr_dB = 10 * np.log10(peak_pwr / avg_pwr)

csv_header = ["timestamp", "N", "Nu", "Nsc", "Np", "Nbl",
              "cfo_hz", "cfo_metric", "ser_pct", "papr_db"]
csv_row = [run_timestamp, N, Nu, Nsc, Np, Nbl,
           f"{best_cfo:.2f}", f"{best_metric:.6f}",
           f"{error_rate * 100:.2f}", f"{papr_dB:.2f}"]
write_header = not os.path.exists(results_csv)
with open(results_csv, "a", newline="") as f:
    w = csv.writer(f)
    if write_header:
        w.writerow(csv_header)
    w.writerow(csv_row)

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(rx_equalized.real, rx_equalized.imag, s=5, alpha=0.5, label="Equalized RX")
ax.scatter(psk_constellation.real, psk_constellation.imag, s=100, marker='x', c='red', linewidths=2, label="QPSK reference")
ax.set_xlabel("In-Phase")
ax.set_ylabel("Quadrature")
ax.set_title(f"Equalized OFDM Symbols (SER = {error_rate:.4f})")
ax.legend()
ax.grid(True)
ax.axis('equal')
plt.savefig(os.path.join(plot_dir, "ofdm_equalized.pdf"), bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 8))
ax.scatter(rx_non_equalized.real, rx_non_equalized.imag, s=5, alpha=0.5, label="Non-equalized RX")
ax.scatter(psk_constellation.real, psk_constellation.imag, s=100, marker='x', c='red', linewidths=2, label="QPSK reference")
ax.set_xlabel("In-Phase")
ax.set_ylabel("Quadrature")
ax.set_title("Non-Equalized OFDM Symbols")
ax.legend()
ax.grid(True)
ax.axis('equal')
plt.savefig(os.path.join(plot_dir, "ofdm_non_equalized.pdf"), bbox_inches="tight")
plt.close(fig)

rx_train_no_cfo = rx_frame[Np : Np + N]
rx_train_freq_nc = np.fft.fft(rx_train_no_cfo) / N
train_useful_nc = np.concatenate([rx_train_freq_nc[:Na + 1], rx_train_freq_nc[N - Na:]])
H_est_nc = train_useful_nc / train_symbols

rx_data_ser_nc = rx_frame[data_start:]
rx_data_ser_nc = rx_data_ser_nc[:n_rx_blocks * sym_len]
rx_blocks_nc = rx_data_ser_nc.reshape(sym_len, n_rx_blocks, order='F')
rx_no_cp_nc = rx_blocks_nc[Np:, :]
rx_freq_nc = np.fft.fft(rx_no_cp_nc, axis=0) / N
data_useful_nc = np.vstack([rx_freq_nc[:Na + 1, :], rx_freq_nc[N - Na:, :]])
eq_nc = (data_useful_nc / H_est_nc[:, np.newaxis]).flatten(order='F')

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
axes[0].scatter(eq_nc.real, eq_nc.imag, s=5, alpha=0.5)
axes[0].scatter(psk_constellation.real, psk_constellation.imag, s=100, marker='x', c='red', linewidths=2)
axes[0].set_xlabel("In-Phase")
axes[0].set_ylabel("Quadrature")
axes[0].set_title("Before CFO Correction")
axes[0].grid(True)
axes[0].axis('equal')

axes[1].scatter(rx_equalized.real, rx_equalized.imag, s=5, alpha=0.5)
axes[1].scatter(psk_constellation.real, psk_constellation.imag, s=100, marker='x', c='red', linewidths=2)
axes[1].set_xlabel("In-Phase")
axes[1].set_ylabel("Quadrature")
axes[1].set_title(f"After CFO Correction (SER = {error_rate:.4f})")
axes[1].grid(True)
axes[1].axis('equal')
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, "ofdm_cfo_comparison.pdf"), bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 8))
ax.plot(tx_signal.real, tx_signal.imag, '-', alpha=0.3)
ax.set_xlabel("In-Phase")
ax.set_ylabel("Quadrature")
ax.set_title("IQ Diagram (TX Signal)")
ax.grid(True)
plt.savefig(os.path.join(plot_dir, "ofdm_iq.pdf"), bbox_inches="tight")
plt.close(fig)

f_psd, pxx = welch(tx_frame, fs=fs, return_onesided=False)
pxx_shift = np.fft.fftshift(pxx)
f_shift = np.fft.fftshift(f_psd)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(f_shift / fs, 10 * np.log10(pxx_shift + 1e-20))
ax.set_xlabel("Normalised Frequency (f / Fs)")
ax.set_ylabel("PSD (dB)")
ax.set_title("Power Spectrum of OFDM Signal")
ax.set_xticks(np.arange(-0.5, 0.51, 0.1))
ax.grid(True)
plt.savefig(os.path.join(plot_dir, "ofdm_psd.pdf"), bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(10, 4))
ax.plot(M_sc)
ax.axvline(start_idx, color='r', ls='--', label=f'peak @ {start_idx}')
ax.set_xlabel("Sample Index d")
ax.set_ylabel("M(d)")
ax.set_title("Schmidl-Cox Timing Metric")
ax.legend()
ax.grid(True)
plt.savefig(os.path.join(plot_dir, "ofdm_frame_sync.pdf"), bbox_inches="tight")
plt.close(fig)

fig, axes = plt.subplots(2, 1, figsize=(10, 8))
sc_idx = np.arange(Nu)
axes[0].plot(sc_idx, np.abs(H_est), 'o-', markersize=2)
axes[0].set_ylabel("|H(k)|")
axes[0].set_title("Estimated Channel – Magnitude")
axes[0].grid(True)
axes[1].plot(sc_idx, np.angle(H_est), 'o-', markersize=2, color='C1')
axes[1].set_xlabel("Subcarrier Index")
axes[1].set_ylabel("∠H(k) (rad)")
axes[1].set_title("Estimated Channel – Phase")
axes[1].grid(True)
plt.tight_layout()
plt.savefig(os.path.join(plot_dir, "ofdm_channel_est.pdf"), bbox_inches="tight")
plt.close(fig)

for pdf in os.listdir(plot_dir):
    if pdf.endswith(".pdf"):
        shutil.copy2(os.path.join(plot_dir, pdf), archive_plot_dir)

sdr_tx.tx_destroy_buffer()
sdr_rx.rx_destroy_buffer()