import pandas as pd
import numpy as np
import neurokit2 as nk
import os

def test_clinical_data():
    """Test loading clinical data only"""
    try:
        data_path = os.path.join('data', 'heart_failure_clinical_records_dataset.csv')
        df = pd.read_csv(data_path)
        print(f"Clinical data loaded successfully: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        print(f"First few rows:")
        print(df.head())
        return True
    except Exception as e:
        print(f"Error loading clinical data: {e}")
        return False

def test_ecg_sample():
    """Test processing a small ECG sample"""
    try:
        # Load just first few rows of MIT-BIH data
        data_path = os.path.join('data', 'mitbih_train.csv')
        df = pd.read_csv(data_path, nrows=5)  # Only first 5 rows
        print(f"ECG sample data loaded: {df.shape}")
        
        # Process one ECG signal
        ecg_signal = df.iloc[0, :-1].values  # All columns except last (label)
        print(f"ECG signal length: {len(ecg_signal)}")
        
        # Try to process with NeuroKit2
        _, r_peaks = nk.ecg_peaks(ecg_signal, sampling_rate=125)
        print(f"R-peaks detected: {len(r_peaks['ECG_R_Peaks'])}")
        
        # Try HRV analysis
        hrv_features = nk.hrv(r_peaks, sampling_rate=125, show=False)
        print(f"HRV features extracted: {hrv_features.shape}")
        print(f"Feature columns: {list(hrv_features.columns)}")
        
        return True
    except Exception as e:
        print(f"Error processing ECG sample: {e}")
        return False

if __name__ == "__main__":
    print("Testing CardioSense Data Processing...")
    print("=" * 50)
    
    print("\n1. Testing clinical data loading:")
    clinical_success = test_clinical_data()
    
    print("\n2. Testing ECG sample processing:")
    ecg_success = test_ecg_sample()
    
    print("\n" + "=" * 50)
    if clinical_success and ecg_success:
        print("✓ All tests passed! Ready to process full dataset.")
    else:
        print("✗ Some tests failed. Check the errors above.")
