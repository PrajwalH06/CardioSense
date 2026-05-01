import neurokit2 as nk
import pandas as pd

def process_ecg_signal(ecg_signal):
    """
    Processes a single ECG signal to extract features.

    Args:
        ecg_signal (pd.Series): A single row from the ECG dataframe.

    Returns:
        dict: A dictionary of extracted features.
    """
    sampling_rate = 125  # The sampling rate of the ECG datasets is 125Hz
    ecg_signal = ecg_signal.dropna().values

    try:
        # Process the ECG signal
        signals, info = nk.ecg_process(ecg_signal, sampling_rate=sampling_rate)

        # Extract features
        features = {
            'Heart_Rate': signals['ECG_Rate'].mean(),
            'HRV_RMSSD': nk.hrv_time(signals, sampling_rate=sampling_rate)['HRV_RMSSD'].values[0],
            'P_wave_amplitude': signals['ECG_P_Onsets'].mean(),
            'Q_wave_amplitude': signals['ECG_Q_Onsets'].mean(),
            'R_wave_amplitude': signals['ECG_R_Onsets'].mean(),
            'S_wave_amplitude': signals['ECG_S_Onsets'].mean(),
            'T_wave_amplitude': signals['ECG_T_Onsets'].mean(),
        }
    except Exception as e:
        # Handle cases where processing fails
        features = {
            'Heart_Rate': None,
            'HRV_RMSSD': None,
            'P_wave_amplitude': None,
            'Q_wave_amplitude': None,
            'R_wave_amplitude': None,
            'S_wave_amplitude': None,
            'T_wave_amplitude': None,
        }

    return features