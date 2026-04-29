import os
import pandas as pd
import torch
import torchaudio
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader

class AudioDataLoader:
    """Handles EDA, splitting, and metadata for Deep-Audio."""
    def __init__(self, metadata_path, dataset_type='urbansound8k'):
        self.metadata_path = metadata_path
        self.dataset_type = dataset_type
        self.df = self._load_dataset()

    def _load_dataset(self):
        """Loads the metadata CSV[cite: 35]."""
        if not os.path.exists(self.metadata_path):
            print(f"Warning: Metadata file not found at {self.metadata_path}. Please download UrbanSound8K.")
            return pd.DataFrame()
        return pd.read_csv(self.metadata_path)

    def get_statistics(self):
        """Calculates class distribution[cite: 36, 37]."""
        if self.df.empty: return None
        stats = self.df['class'].value_counts()
        print("--- Class Distribution ---")
        print(stats)
        return stats

    def create_train_val_test(self, split_ratios=[0.7, 0.15, 0.15]):
        """Creates a stratified split to ensure all classes are represented equally[cite: 38, 39]."""
        if self.df.empty: return None, None, None
        
        # First split: Separate out the training set
        train_df, temp_df = train_test_split(
            self.df, test_size=(1 - split_ratios[0]), 
            stratify=self.df['class'], random_state=42
        )
        
        # Second split: Divide the remainder into validation and test sets
        val_df, test_df = train_test_split(
            temp_df, test_size=(split_ratios[2] / (split_ratios[1] + split_ratios[2])), 
            stratify=temp_df['class'], random_state=42
        )
        
        print(f"Splits created -> Train: {len(train_df)} | Val: {len(val_df)} | Test: {len(test_df)}")
        return train_df, val_df, test_df


class DeepAudioDataset(Dataset):
    """PyTorch Dataset for loading audio and converting to Log-Mel Spectrograms."""
    def __init__(self, dataframe, audio_dir, target_sample_rate=22050, n_mels=64, max_length=173):
        self.dataframe = dataframe
        self.audio_dir = audio_dir
        self.target_sample_rate = target_sample_rate
        self.n_mels = n_mels
        self.max_length = max_length
        
        # Audio transformation pipeline
        self.mel_spectrogram = torchaudio.transforms.MelSpectrogram(
            sample_rate=target_sample_rate,
            n_fft=1024,
            hop_length=512,
            n_mels=n_mels
        )
        self.amplitude_to_db = torchaudio.transforms.AmplitudeToDB()

    def __len__(self):
        return len(self.dataframe)

    def __getitem__(self, idx):
        row = self.dataframe.iloc[idx]
        file_name = row['slice_file_name']
        fold = f"fold{row['fold']}"
        file_path = os.path.join(self.audio_dir, fold, file_name)
        class_id = row['classID']

        try:
            waveform, sample_rate = torchaudio.load(file_path)
        except Exception as e:
            # Return a blank tensor if a corrupted file is encountered to prevent training crashes
            return torch.zeros(1, self.n_mels, self.max_length), class_id

        # 1. Resample if the audio doesn't match our target (22050 Hz)
        if sample_rate != self.target_sample_rate:
            resampler = torchaudio.transforms.Resample(sample_rate, self.target_sample_rate)
            waveform = resampler(waveform)

        # 2. Convert stereo to mono by averaging channels
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)

        # 3. Convert to Log-Mel Spectrogram
        mel_spec = self.mel_spectrogram(waveform)
        log_mel_spec = self.amplitude_to_db(mel_spec)

        # 4. Standardize the time dimension (pad with zeros if too short, truncate if too long)
        if log_mel_spec.shape[2] > self.max_length:
            log_mel_spec = log_mel_spec[:, :, :self.max_length]
        else:
            padding = self.max_length - log_mel_spec.shape[2]
            log_mel_spec = torch.nn.functional.pad(log_mel_spec, (0, padding))

        return log_mel_spec, class_id

# Example usage for testing the file locally
if __name__ == "__main__":
    print("Testing DataLoader pipeline...")
    # Update these paths to where you extract UrbanSound8K
    dummy_csv_path = "../data/raw/UrbanSound8K/metadata/UrbanSound8K.csv" 
    
    loader = AudioDataLoader(dummy_csv_path)
    if not loader.df.empty:
        loader.get_statistics()
        train, val, test = loader.create_train_val_test()