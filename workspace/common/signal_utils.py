import numpy as np
from scipy.fft import fft, fftfreq
import pywt


def fft_signals(
    signals: np.ndarray, 
    fs: float
) -> tuple[np.ndarray, np.ndarray]:
    """
    Transform signals into frequency domain by FFT.

    Args:
        signals (np.ndarray): Signals to be transformed.
        fs (float): Sampling frequency.

    Returns:
        tuple[np.ndarray, np.ndarray]: Frequencies and amplitude spectrum.
            Frequencies: (Frequencies).
            Amplitude spectrum: (Frequencies, Channels) or (Frequencies).
    """
    if signals.ndim not in [1, 2]:
        raise ValueError(
            f"signals must be 1-D or 2-D array, but got {signals.ndim}-D."
        )
    
    if fs <= 0:
        raise ValueError("Sampling frequency must be positive value.")
    
    n_samples: int = signals.shape[0]
    
    signals_fft = fft(signals, axis=0)
    signals_fft = signals_fft[:n_samples // 2]
    amp = np.abs(signals_fft) / n_samples
    amp[1:] = amp[1:] * 2
    
    f = fftfreq(n_samples, 1 / fs)
    f = f[:n_samples // 2]
    
    return f, amp


def cwt_freq(
    f_min: float, 
    f_max: float, 
    f_num: int, 
    use_log_scale: bool = False
) -> np.ndarray:
    """
    Generate frequency series for CWT.

    Args:
        f_min (float): Minimum frequency to analyze.
        f_max (float): Maximum frequency to analyze.
        f_num (int): Number of frequency bins.
        use_log_scale (bool, optional): Use logarithmic scale for frequencies. 
            Defaults to False.

    Returns:
        np.ndarray: Frequency series. (Frequencies)
    """
    if f_min <= 0:
        raise ValueError(f"f_min must be positive value, but got {f_min}.")
    
    if f_max <= 0:
        raise ValueError(f"f_max must be positive value, but got {f_max}.")
    
    if f_max <= f_min:
        raise ValueError(
            f"f_max must be larger than f_min, but got f_max: {f_max}, "
            f"f_min: {f_min}."
        )
    
    if f_num <= 0:
        raise ValueError(f"f_num must be positive value, but got {f_num}.")
    
    # Compute frequency series
    # (Frequencies)
    # Use logarithmic scale
    if use_log_scale:
        return np.geomspace(
            f_min, f_max, f_num, dtype=np.float32
        )
    # Use linear scale
    else:
        return np.linspace(
            f_min, f_max, f_num, dtype=np.float32
        )


def cwt_signals(
    signals: np.ndarray, 
    fs: float, 
    f_min: float, 
    f_max: float, 
    f_num: int, 
    wavelet: str, 
    use_log_scale: bool = False
) -> tuple[np.ndarray, np.ndarray]:
    """
    Transform signals into scalograms by CWT.

    Args:
        signals (np.ndarray): Input signals. (Time, Channels) or (Time).
        fs (float): Sampling frequency.
        f_min (float): Minimum frequency to analyze.
        f_max (float): Maximum frequency to analyze.
        f_num (int): Number of frequency bins.
        wavelet (str): Wavelet name.
        output_dim_order (str, optional): Output dimension order. Defaults to "freq_time".
        use_log_scale (bool, optional): Use logarithmic scale for frequencies. 
            Defaults to False.

    Returns:
        tuple[np.ndarray, np.ndarray]: Frequency series and amplitude scalograms. 
            Frequency series: (Frequencies). 
            Amplitude scalograms: (Frequencies, Time, Channels) or (Frequencies, Time).
    """
    if signals.ndim not in [1, 2]:
        raise ValueError(
            f"signals must be 1-D or 2-D array, but got {signals.ndim}-D."
        )
    
    if fs <= 0:
        raise ValueError("Sampling frequency must be positive value.")
    
    if f_min <= 0:
        raise ValueError(f"f_min must be positive value, but got {f_min}.")
    
    if f_max <= f_min:
        raise ValueError(
            f"f_max must be larger than f_min, but got f_max: {f_max}, "
            f"f_min: {f_min}."
        )
    
    if f_num <= 0:
        raise ValueError(f"f_num must be positive value, but got {f_num}.")
    
    # Compute frequency series
    f_target: np.ndarray = cwt_freq(
        f_min=f_min, 
        f_max=f_max, 
        f_num=f_num, 
        use_log_scale=use_log_scale
    )
    
    # Compute scales for target frequencies
    # (Frequencies)
    scales: np.ndarray = pywt.frequency2scale(
        wavelet=wavelet, 
        freq=f_target
    ) * fs
    
    # Compute CWT coefficients
    # (Frequencies, Time) or (Frequencies, Time, Channels)
    coef, _ = pywt.cwt(
        data=signals, 
        scales=scales, 
        wavelet=wavelet, 
        sampling_period=1 / fs, 
        axis=0
    )
    
    # Compute amplitude by absolute value
    # (Frequencies, Time) or (Frequencies, Time, Channels)
    amplitude: np.ndarray = np.abs(coef)
    
    return f_target, amplitude
