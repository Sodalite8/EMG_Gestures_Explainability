import numpy as np
from scipy.signal import butter, filtfilt


def filter_signals_butter_bandpass(
    signals: np.ndarray, 
    fs: float, 
    lowcut: float, 
    highcut: float, 
    order: int
) -> np.ndarray:
    
    if signals.ndim not in [1, 2]:
        raise ValueError(
            f"signals must be 1-D or 2-D array, but got {signals.ndim}-D."
        )
    
    if fs <= 0:
        raise ValueError("Sampling frequency must be positive value.")
    
    if lowcut <= 0:
        raise ValueError(f"lowcut must be positive value, but got {lowcut}.")
    
    if highcut <= 0:
        raise ValueError(f"highcut must be positive value, but got {highcut}.")
    
    if lowcut >= highcut:
        raise ValueError(
            f"lowcut must be lower than highcut, but got lowcut: {lowcut}, "
            f"highcut: {highcut}."
        )
    
    if lowcut >= fs / 2:
        raise ValueError(
            f"lowcut must be lower than Nyquist frequency (fs/2), "
            f"but got lowcut: {lowcut}, fs/2: {fs/2}."
        )
    
    if highcut >= fs / 2:
        raise ValueError(
            f"highcut must be lower than Nyquist frequency (fs/2), "
            f"but got highcut: {highcut}, fs/2: {fs/2}."
        )
    
    if order <= 0:
        raise ValueError(f"order must be positive value, but got {order}.")
    
    b, a = butter(
        N=order, 
        Wn=[lowcut, highcut], 
        btype="bandpass", 
        fs=fs
    )
    
    signals_filtered: np.ndarray = filtfilt(
        b=b, 
        a=a, 
        x=signals, 
        axis=0
    )
    
    return signals_filtered


def normalize_signals_abs_max(
    signals: np.ndarray, 
    abs_max: np.ndarray
) -> np.ndarray:
    
    if signals.ndim not in [1, 2]:
        raise ValueError(
            f"signals must be 1-D or 2-D array, but got {signals.ndim}-D."
        )
    
    if abs_max.ndim != 1:
        raise ValueError(
            f"abs_max must be 1-D array, but got {abs_max.ndim}-D."
        )
    
    if signals.shape[1] != abs_max.shape[0]:
        raise ValueError(
            f"The length of abs_max must be equal to the number of channels "
            f"in signals. But got signals shape: {signals.shape}, "
            f"abs_max shape: {abs_max.shape}."
        )
    
    if np.any(abs_max <= 0):
        raise ValueError("All elements in abs_max must be positive values.")
    
    # Avoid division by zero
    EPS: float = 1e-10
    
    # (Time, Channels)
    signals_normalized: np.ndarray = signals / (abs_max + EPS)
    
    # Clip to the range [-1.0, 1.0]
    signals_normalized = np.clip(signals_normalized, -1.0, 1.0)
    
    return signals_normalized
