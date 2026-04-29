import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader

# Import our custom modules
from ml_core.data_loader import AudioDataLoader, DeepAudioDataset
from ml_core.models.deep_audio import DeepAudioAdvanced
from ml_core.training.utils import EarlyStopping, calculate_accuracy
from ml_core.training.advanced_trainer import CurriculumLearningScheduler, MixupAugmentation

def train_model():
    print("Initializing Deep-Audio Training Pipeline...")
    
    # Configuration
    BATCH_SIZE = 32
    EPOCHS = 100
    LEARNING_RATE = 0.001
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {DEVICE}")

    # 1. Prepare Data
    # IMPORTANT: Update this path to your extracted UrbanSound8K metadata CSV!
    csv_path = "data/raw/UrbanSound8K/metadata/UrbanSound8K.csv"
    audio_dir = "data/raw/UrbanSound8K/audio/"
    
    loader = AudioDataLoader(csv_path)
    train_df, val_df, _ = loader.create_train_val_test()
    
    if train_df is None:
        print("Data load failed. Please check paths and download dataset.")
        return

    train_dataset = DeepAudioDataset(train_df, audio_dir)
    val_dataset = DeepAudioDataset(val_df, audio_dir)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=4)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=4)

    # 2. Initialize Model, Optimizer, and Loss
    model = DeepAudioAdvanced(num_classes=10).to(DEVICE)
    # Using AdamW with weight decay as requested in roadmap
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4) 
    criterion = nn.CrossEntropyLoss()
    
    # 3. Initialize Advanced Techniques
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    curriculum = CurriculumLearningScheduler(total_epochs=EPOCHS)
    mixup = MixupAugmentation(alpha=0.2)
    early_stopping = EarlyStopping(patience=10, verbose=True)

    # 4. Training Loop
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        
        # Get current noise level for Curriculum Learning
        current_snr = curriculum.get_snr_for_epoch(epoch)
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            # Add progressive noise
            inputs = curriculum.add_curriculum_noise(inputs, current_snr)
            
            optimizer.zero_grad()
            
            # Apply Mixup 50% of the time
            if torch.rand(1).item() > 0.5:
                mixed_x, y_a, y_b, lam = mixup.apply_mixup(inputs, labels)
                outputs = model(mixed_x)
                loss = mixup.mixup_criterion(criterion, outputs, y_a, y_b, lam)
            else:
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            running_acc += calculate_accuracy(outputs, labels).item() * inputs.size(0)
            
        epoch_loss = running_loss / len(train_loader.dataset)
        epoch_acc = running_acc / len(train_loader.dataset)
        
        # 5. Validation Loop
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        with torch.no_grad():
            for val_inputs, val_labels in val_loader:
                val_inputs, val_labels = val_inputs.to(DEVICE), val_labels.to(DEVICE)
                val_outputs = model(val_inputs)
                loss = criterion(val_outputs, val_labels)
                val_loss += loss.item() * val_inputs.size(0)
                val_acc += calculate_accuracy(val_outputs, val_labels).item() * val_inputs.size(0)
                
        val_loss = val_loss / len(val_loader.dataset)
        val_acc = val_acc / len(val_loader.dataset)
        
        print(f'Epoch {epoch+1}/{EPOCHS} | Train Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f} | Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | SNR: {current_snr:.1f}dB')
        
        scheduler.step()
        
        # Check early stopping
        early_stopping(val_loss, model)
        if early_stopping.early_stop:
            print("Early stopping triggered. Training stopped.")
            break

    print("Training complete. Best model saved to ml_core/weights/best_model.pt")

if __name__ == "__main__":
    # Ensure you are running this from the root 'deep-audio-project' folder
    # python -m ml_core.training.train
    train_model()