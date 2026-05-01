import pandas as pd
import numpy as np
import neurokit2 as nk
import os

def process_ecg_data(ecg_data_path):
    """
    Processes ECG data from a CSV file to extract relevant features using NeuroKit2.
    Assumes the CSV contains raw ECG signals and the last column is the label.
    """
    print(f"Loading ECG data from: {ecg_data_path}")
    try:
        df_ecg = pd.read_csv(ecg_data_path)
        # Assuming the last column is the target/label and the rest are ECG signals
        ecg_signals_raw = df_ecg.iloc[:, :-1] # All columns except the last one
        ecg_labels = df_ecg.iloc[:, -1]      # The last column as labels
        print(f"ECG data loaded with shape: {ecg_signals_raw.shape}, Labels shape: {ecg_labels.shape}")
    except Exception as e:
        print(f"Error loading ECG CSV file: {e}")
        return None, None

    all_ecg_features = []
    # Process each row as an ECG signal
    for i in range(ecg_signals_raw.shape[0]):
        ecg_signal = ecg_signals_raw.iloc[i].values.flatten()

        # Process the ECG signal
        try:
            # Delineate R-peaks and other features
            # Assuming a sampling rate of 125 Hz for MIT-BIH dataset
            _, r_peaks = nk.ecg_peaks(ecg_signal, sampling_rate=125)
            # Extract HRV features
            hrv_features = nk.hrv(r_peaks, sampling_rate=125, show=False)

            # Convert hrv_features to a dictionary and append
            ecg_features_dict = hrv_features.to_dict('records')[0]
            all_ecg_features.append(ecg_features_dict)
        except Exception as e:
            print(f"Error processing ECG signal {i}: {e}")
            # Append a row of NaNs if processing fails for a signal
            if all_ecg_features: # If some features were already processed, use their keys
                all_ecg_features.append({key: np.nan for key in all_ecg_features[0].keys()})
            else: # If this is the first signal and it failed, we need to define some keys
                print("First ECG signal failed, cannot determine feature keys. Skipping this signal.")
                continue

    if not all_ecg_features:
        print("No ECG features could be extracted.")
        return None, None

    ecg_features_df = pd.DataFrame(all_ecg_features)
    print(f"Extracted ECG features shape: {ecg_features_df.shape}")
    return ecg_features_df, ecg_labels

def load_clinical_data(clinical_data_path):
    """
    Loads clinical data from a CSV file.
    """
    print(f"Loading clinical data from: {clinical_data_path}")
    try:
        clinical_df = pd.read_csv(clinical_data_path)
        print(f"Clinical data loaded with shape: {clinical_df.shape}")
        return clinical_df
    except Exception as e:
        print(f"Error loading clinical data: {e}")
        return None

def merge_data(ecg_features_df, ecg_labels, clinical_df):
    """
    Merges ECG features, ECG labels, and clinical data.
    """
    print("Merging ECG features, labels, and clinical data...")
    if ecg_features_df is None or ecg_labels is None or clinical_df is None:
        print("Cannot merge: one of the dataframes/series is None.")
        return None

    # For simplicity, we'll concatenate them. In a real scenario, you'd need
    # a common identifier to merge these datasets properly. As these datasets
    # (MIT-BIH and Heart Failure Clinical Records) do not share a common ID,
    # this concatenation assumes a direct correspondence which might not be accurate.
    # This approach is for initial setup and demonstration purposes.

    # First, combine ECG features and labels, renaming the labels to 'target'
    ecg_data_combined = pd.concat([ecg_features_df, ecg_labels.rename('target')], axis=1)

    # Now, merge with clinical data. This is a placeholder.
    # If the number of rows don't match, this will require more sophisticated
    # merging strategies or data alignment.
    if len(ecg_data_combined) == len(clinical_df):
        merged_df = pd.concat([ecg_data_combined, clinical_df], axis=1)
        print(f"Data merged by concatenation. New shape: {merged_df.shape}")
    else:
        print("Warning: Number of ECG records and clinical records do not match.")
        print("Attempting to merge based on index, but this might not be accurate without a common ID.")
        # This is a simplistic merge. A robust solution requires a common identifier.
        merged_df = ecg_data_combined.join(clinical_df, how='outer')
        print(f"Data merged using outer join on index. New shape: {merged_df.shape}")

    return merged_df

def main():
    # This main function orchestrates the data processing pipeline.
    # It loads ECG data, extracts features, loads clinical data,
    # merges them (with the assumption that there's no common ID,
    # so they are concatenated), and saves the processed data.
    # After running this script, the 'processed_cardio_data.csv'
    # will be available for model training using 'heart_predictor.py'.
    data_dir = os.path.join(os.path.dirname(__file__), 'data')
    ecg_data_path = os.path.join(data_dir, 'mitbih_train.csv') # Using MIT-BIH train data
    clinical_data_path = os.path.join(data_dir, 'heart_failure_clinical_records_dataset.csv') # Assuming this is the clinical data file
    output_processed_data_path = os.path.join(data_dir, 'processed_cardio_data.csv')

    # Process ECG data
    ecg_features_df, ecg_labels = process_ecg_data(ecg_data_path)
    if ecg_features_df is None or ecg_labels is None:
        print("Failed to process ECG data. Exiting.")
        return

    # Load clinical data
    clinical_df = load_clinical_data(clinical_data_path)
    if clinical_df is None:
        print("Failed to load clinical data. Exiting.")
        return

    # Merge data
    merged_df = merge_data(ecg_features_df, ecg_labels, clinical_df)
    if merged_df is None:
        print("Failed to merge data. Exiting.")
        return

    # Save processed data
    try:
        merged_df.to_csv(output_processed_data_path, index=False)
        print(f"Processed data saved to: {output_processed_data_path}")
    except Exception as e:
        print(f"Error saving processed data: {e}")

if __name__ == "__main__":
    main()