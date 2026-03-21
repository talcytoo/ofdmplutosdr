# ece132a.py
import numpy as np


def ofdm_modulate(symbols_par, N, Na, Np):
    if symbols_par.ndim == 1:
        symbols_par = symbols_par[:, np.newaxis]
    Nbl_loc = symbols_par.shape[1]
    ci_N = np.zeros((N, Nbl_loc), dtype=complex)
    ci_N[:Na + 1, :] = symbols_par[:Na + 1, :]
    ci_N[N - Na:, :] = symbols_par[Na + 1:, :]
    a_N = N * np.fft.ifft(ci_N, axis=0)
    a_NT = np.vstack([a_N[-Np:, :], a_N])
    return a_NT


def demod_with_cfo(rx_frame_raw, cfo_hz, N, Na, Np, Nu, N_train, Nbl, train_symbols, psk_constellation, fs):
    sym_len_loc = N + Np
    n_vec = np.arange(len(rx_frame_raw))
    rx_corr = rx_frame_raw * np.exp(-1j * 2 * np.pi * cfo_hz * n_vec / fs)
    tr_time = rx_corr[Np : Np + N]
    tr_freq = np.fft.fft(tr_time) / N
    tr_use = np.concatenate([tr_freq[:Na + 1], tr_freq[N - Na:]])
    H_est_c = tr_use / train_symbols
    d_start = N_train * sym_len_loc
    d_time = rx_corr[d_start + Np : d_start + Np + N]
    d_freq = np.fft.fft(d_time) / N
    d_use = np.concatenate([d_freq[:Na + 1], d_freq[N - Na:]])
    eq_c = d_use / H_est_c
    dists = np.min(np.abs(eq_c[:, np.newaxis] - psk_constellation[np.newaxis, :]) ** 2, axis=1)
    return np.mean(dists)


def cgauss_rv(mu, sigmasq, N):
    N = int(N)
    sigmasq = float(sigmasq)
    if N < 0:
        raise ValueError("N must be >= 0")
    if sigmasq < 0:
        raise ValueError("sigmasq must be >= 0")

    std_per_dim = np.sqrt(sigmasq / 2.0)
    n_real = np.random.randn(N) * std_per_dim
    n_imag = np.random.randn(N) * std_per_dim
    n = (n_real + 1j * n_imag) + mu
    return n


def get_const(digmod, Es):
    digmod = str(digmod).upper().replace(" ", "")
    Es = float(Es)

    if Es < 0:
        raise ValueError("Es must be >= 0")

    if digmod == "OOK":
        S = np.array([0, 1], dtype=complex)

    elif digmod == "BPSK":
        S = np.array([-1, 1], dtype=complex)

    elif digmod == "QPSK" or digmod == "4-PSK":
        M = 4
        S = np.exp(1j * 2 * np.pi * np.arange(M) / M + 1j * np.pi / 4)

    elif digmod.endswith("-PSK"):
        M = int(digmod.replace("-PSK", ""))
        if M <= 0:
            raise ValueError("M must be positive")
        S = np.exp(1j * 2 * np.pi * np.arange(M) / M)

    elif digmod.endswith("-PAM"):
        M = int(digmod.replace("-PAM", ""))
        if M <= 0:
            raise ValueError("M must be positive")
        S = np.arange(-(M - 1), M, 2, dtype=complex)

    elif digmod.endswith("-QAM"):
        M = int(digmod.replace("-QAM", ""))
        if M <= 0:
            raise ValueError("M must be positive")
        k = int(np.sqrt(M))
        if k * k != M:
            raise ValueError(f"M-QAM requires M to be a perfect square, got {M}")
        levels = np.arange(-(k - 1), k, 2)
        I, Q = np.meshgrid(levels, levels)
        S = (I + 1j * Q).flatten().astype(complex)

    else:
        raise ValueError(f"Unknown modulation scheme: {digmod}")

    current_Es = np.mean(np.abs(S) ** 2)
    if current_Es > 0:
        S = S * np.sqrt(Es / current_Es)

    return S


def get_const_metrics(S):
    S = np.asarray(S).flatten()
    M = len(S)

    Es = np.mean(np.abs(S) ** 2) if M > 0 else 0.0

    if M <= 1:
        dmin = 0.0
    else:
        dmin = np.inf
        for i in range(M):
            for j in range(i + 1, M):
                d = np.abs(S[i] - S[j])
                if d < dmin:
                    dmin = d

    return Es, dmin, M


def gen_rand_symbols(S, N):
    S = np.asarray(S).flatten()
    N = int(N)
    if N < 0:
        raise ValueError("N must be >= 0")

    M = len(S)
    if M == 0:
        return np.array([], dtype=complex)

    indices = np.random.randint(0, M, size=N)
    s = S[indices]
    return s


def min_dist_detection(y, S):
    y = np.asarray(y).flatten()
    S = np.asarray(S).flatten()

    if len(S) == 0:
        raise ValueError("Constellation S must be non-empty")

    distances = np.abs(y[:, np.newaxis] - S[np.newaxis, :])
    min_indices = np.argmin(distances, axis=1)
    s = S[min_indices]
    return s


def calc_error_rate(s1, s2):
    s1 = np.asarray(s1).flatten()
    s2 = np.asarray(s2).flatten()

    if len(s1) != len(s2):
        raise ValueError("Sequences must have the same length")

    N = len(s1)
    if N == 0:
        return 0.0

    num_errors = np.sum(np.abs(s1 - s2) > 1e-10)
    error_rate = num_errors / N
    return error_rate


def gen_rand_qam_symbols(N, M=4):
    M = int(M)
    if M <= 0:
        raise ValueError("M must be positive")
    sqrtM = int(np.sqrt(M))
    if sqrtM * sqrtM != M:
        raise ValueError("M must be a square QAM size (e.g., 4, 16, 64, ...)")

    levels = np.arange(-(sqrtM - 1), sqrtM, 2, dtype=float)
    I, Q = np.meshgrid(levels, levels)
    constellation = (I + 1j * Q).reshape(-1)

    avg_E = np.mean(np.abs(constellation) ** 2)
    constellation = constellation / np.sqrt(avg_E)

    idx = np.random.randint(0, M, size=int(N))
    symbols = constellation[idx]
    return symbols, constellation


def create_pulse_train(symbols, sps):
    sps = int(sps)
    if sps <= 0:
        raise ValueError("sps must be a positive integer")

    symbols = np.asarray(symbols)
    pulse_train = np.zeros(len(symbols) * sps, dtype=complex)
    pulse_train[::sps] = symbols
    return pulse_train


def get_rc_pulse(beta, span, sps):
    beta = float(beta)
    span = int(span)
    sps = int(sps)

    if beta < 0 or beta > 1:
        raise ValueError("beta must be between 0 and 1")
    if span < 0:
        raise ValueError("span must be >= 0")
    if sps <= 0:
        raise ValueError("sps must be a positive integer")

    n = np.arange(-span * sps, span * sps + 1, dtype=float)
    t = n / sps

    if beta == 0.0:
        pulse = np.sinc(t)
    else:
        denom = 1.0 - (2.0 * beta * t) ** 2
        pulse = np.sinc(t) * np.cos(np.pi * beta * t) / denom

        eps = 1e-12
        singular = np.abs(denom) < eps
        if np.any(singular):
            ts = t[singular]
            pulse[singular] = (np.pi / 4.0) * np.sinc(1.0 / (2.0 * beta))

    energy = np.sum(np.abs(pulse) ** 2)
    if energy > 0:
        pulse = pulse / np.sqrt(energy)

    return pulse


def get_rrc_pulse(beta, span, sps):
    beta = float(beta)
    span = int(span)
    sps = int(sps)

    if beta < 0 or beta > 1:
        raise ValueError("beta must be between 0 and 1")
    if span < 0:
        raise ValueError("span must be >= 0")
    if sps <= 0:
        raise ValueError("sps must be a positive integer")

    n = np.arange(-span * sps, span * sps + 1, dtype=float)
    t = n / sps

    pulse = np.zeros_like(t)

    # general case
    num = np.sin(np.pi * t * (1.0 - beta)) + 4.0 * beta * t * np.cos(np.pi * t * (1.0 + beta))
    denom = np.pi * t * (1.0 - (4.0 * beta * t) ** 2)
    with np.errstate(divide='ignore', invalid='ignore'):
        pulse = num / denom

    # t = 0 case
    zero_idx = (t == 0.0)
    pulse[zero_idx] = 1.0 - beta + 4.0 * beta / np.pi

    # t = ±1/(4β) case
    if beta != 0:
        eps = 1e-10
        singular = np.abs(np.abs(t) - 1.0 / (4.0 * beta)) < eps
        pulse[singular] = (beta / np.sqrt(2.0)) * (
            (1.0 + 2.0 / np.pi) * np.sin(np.pi / (4.0 * beta))
            + (1.0 - 2.0 / np.pi) * np.cos(np.pi / (4.0 * beta))
        )

    energy = np.sum(np.abs(pulse) ** 2)
    if energy > 0:
        pulse = pulse / np.sqrt(energy)

    return pulse
