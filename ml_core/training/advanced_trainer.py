import torch
import numpy as np

class CurriculumLearningScheduler:
    """Progressive training with gradually increasing difficulty (noise injection)"""
    def __init__(self, total_epochs=100, schedule_type='linear'):
        self.total_epochs = total_epochs
        self.schedule_type = schedule_type

    def get_snr_for_epoch(self, epoch):
        """Returns target Signal-to-Noise Ratio for current epoch"""
        if self.schedule_type == 'linear':
            # SNR from 30dB (clean) to 5dB (very noisy)
            snr = 30 - (25 * (epoch / self.total_epochs))
        else:
            snr = 30
        return max(snr, 5.0) # Minimum 5dB SNR

    def add_curriculum_noise(self, features, snr_db):
        """Add Gaussian noise based on target SNR to the batch"""
        # Calculate signal power
        signal_power = torch.mean(features ** 2)
        # Calculate noise power needed for target SNR
        noise_power = signal_power / (10 ** (snr_db / 10))
        # Generate noise
        noise = torch.randn_like(features) * torch.sqrt(noise_power)
        return features + noise

class MixupAugmentation:
    """Mixup augmentation for audio samples"""
    def __init__(self, alpha=0.2):
        self.alpha = alpha

    def apply_mixup(self, x, y):
        """Mix a batch of samples with a random permutation of itself"""
        if self.alpha > 0:
            lam = np.random.beta(self.alpha, self.alpha)
        else:
            lam = 1

        batch_size = x.size()[0]
        index = torch.randperm(batch_size).to(x.device)

        mixed_x = lam * x + (1 - lam) * x[index, :]
        y_a, y_b = y, y[index]
        return mixed_x, y_a, y_b, lam

    @staticmethod
    def mixup_criterion(criterion, pred, y_a, y_b, lam):
        return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)