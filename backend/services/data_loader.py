import pandas as pd
import os
from scipy.io import loadmat

def load_heart_failure_clinical_records_dataset(file_path):
    """
    Loads the UCI Heart Failure clinical records dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    return pd.read_csv(file_path)

def load_ecg_data_mat(file_path):
    """
    Loads the ECG data from the .mat file.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"ECGData.mat not found at {file_path}")
    return loadmat(file_path)

def load_mitbih_train_csv(file_path):
    """
    Loads the MIT-BIH Arrhythmia Database training CSV.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    return pd.read_csv(file_path)

def load_mitbih_test_csv(file_path):
    """
    Loads the MIT-BIH Arrhythmia Database test CSV.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    return pd.read_csv(file_path)

def load_ptbdb_abnormal_csv(file_path):
    """
    Loads the PTB Diagnostic ECG Database abnormal CSV.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    return pd.read_csv(file_path)

def load_ptbdb_normal_csv(file_path):
    """
    Loads the PTB Diagnostic ECG Database normal CSV.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    return pd.read_csv(file_path)

def load_heart_csv(file_path):
    """
    Loads the general heart CSV dataset.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    return pd.read_csv(file_path)
