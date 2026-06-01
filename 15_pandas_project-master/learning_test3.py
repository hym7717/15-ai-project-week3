import os
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchaudio
import torchaudio.transforms as T
import soundfile as sf  # 👈 안정적인 오디오 로드를 위해 추가

# ==========================================
# 1. 하이퍼파라미터 및 환경 설정
# ==========================================
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🔥 Using Device: {DEVICE}")

BATCH_SIZE = 64
EPOCHS = 20
LEARNING_RATE = 0.001
TARGET_SR = 16000  
DURATION = 4       
NUM_SAMPLES = TARGET_SR * DURATION

# ==========================================
# 2. JSON 매핑 및 구간 크롭 지원 커스텀 데이터셋
# ==========================================
class AdvancedFallDataset(Dataset):
    def __init__(self, wav_paths, json_paths, labels, target_sr=TARGET_SR, num_samples=NUM_SAMPLES):
        self.wav_paths = wav_paths
        self.json_paths = json_paths
        self.labels = labels
        self.target_sr = target_sr
        self.num_samples = num_samples
        
        # GPU 가속 전처리를 위한 오디오 변환기 정의 (텐서 연산이므로 안전합니다)
        self.mel_spectrogram = T.MelSpectrogram(
            sample_rate=self.target_sr,
            n_fft=1024,
            hop_length=512,
            n_mels=64
        ).to(DEVICE)
        
        self.amplitude_to_db = T.AmplitudeToDB().to(DEVICE)

    def __len__(self):
        return len(self.wav_paths)

    def __getitem__(self, idx):
        wav_path = self.wav_paths[idx]
        json_path = self.json_paths[idx]
        label = self.labels[idx]
        
        # 1. [수정] torchaudio.load 대신 soundfile을 사용하여 안정적으로 오디오 로드
        # sf.read는 기본적으로 (samples, channels) 형태로 데이터를 읽어옵니다.
        speech, sr = sf.read(wav_path)
        
        # 파이토치 규격인 (channels, samples) 형태로 변환 및 텐서화
        if len(speech.shape) == 1:  # 모노(1채널)인 경우
            waveform = torch.tensor(speech, dtype=torch.float32).unsqueeze(0)
        else:  # 스테레오(2채널 이상)인 경우
            waveform = torch.tensor(speech, dtype=torch.float32).T
        
        # 2. JSON 라벨 파일이 매핑되어 있다면 정확한 사고 구간 크롭(Crop)
        if json_path and os.path.exists(json_path):
            with open(json_path, 'r', encoding='utf-8') as f:
                try:
                    meta_data = json.load(f)
                    if 'annotations' in meta_data and len(meta_data['annotations']) > 0:
                        area = meta_data['annotations'][0].get('area', None)
                        if area:
                            start_sec = area['start']
                            end_sec = area['end']
                            
                            # 초(Second) 단위를 원본 sr 기준 샘플 인덱스로 변환
                            start_sample = int(start_sec * sr)
                            end_sample = int(end_sec * sr)
                            
                            # 핵심 사고 구간만 슬라이싱
                            if start_sample < waveform.shape[1]:
                                waveform = waveform[:, start_sample:end_sample]
                except Exception as e:
                    pass

        # 3. 스테레오인 경우 모노로 다시 압축 채널 변환 (예외 보장용)
        if waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # 4. 샘플링 레이트가 다르면 리샘플링
        if sr != self.target_sr:
            resample = T.Resample(orig_freq=sr, new_freq=self.target_sr)
            waveform = resample(waveform)
            
        # 5. 길이를 4초로 고정 (Padding 또는 Truncation)
        if waveform.shape[1] > self.num_samples:
            waveform = waveform[:, :self.num_samples]
        elif waveform.shape[1] < self.num_samples:
            pad_len = self.num_samples - waveform.shape[1]
            waveform = torch.nn.functional.pad(waveform, (0, pad_len))
            
        # GPU 연산을 위해 텐서 이동
        waveform = waveform.to(DEVICE)
        
        # 6. 멜-스펙트로그램 및 로그(dB) 변환 
        mel = self.mel_spectrogram(waveform)
        mel_db = self.amplitude_to_db(mel)
        
        return mel_db, torch.tensor(label, dtype=torch.long)

# ==========================================
# 3. WAV 폴더와 JSON 폴더 매핑 함수
# ==========================================
def load_data_list(wav_dir, json_dir, label):
    wav_paths = []
    json_paths = []
    labels = []
    
    if os.path.exists(wav_dir):
        for file in os.listdir(wav_dir):
            if file.endswith('.wav'):
                wav_path = os.path.join(wav_dir, file)
                
                base_name = os.path.splitext(file)[0]
                json_file = base_name.rstrip("_label") + '.json'
                json_path = os.path.join(json_dir, json_file)
                
                wav_paths.append(wav_path)
                
                if os.path.exists(json_path):
                    json_paths.append(json_path)
                else:
                    json_paths.append(None)
                
                labels.append(label)
                
    return wav_paths, json_paths, labels

# ==========================================
# 4. 딥러닝 모델 설계 (Audio 2D CNN)
# ==========================================
class AudioCNN(nn.Module):
    def __init__(self):
        super(AudioCNN, self).__init__()
        self.conv_layers = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.adaptive_pool = nn.AdaptiveAvgPool2d((4, 4))
        
        self.fc_layers = nn.Sequential(
            nn.Linear(64 * 4 * 4, 128),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(128, 2)  
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc_layers(x)
        return x

# ==========================================
# 5. 학습 및 검증 루프 정의
# ==========================================
def train_model(model, train_loader, val_loader, criterion, optimizer, epochs=EPOCHS):
    best_val_loss = float('inf')
    
    for epoch in range(epochs):
        # --- 훈련 단계 ---
        model.train()
        train_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total_train += labels.size(0)
            correct_train += predicted.eq(labels).sum().item()
            
        epoch_train_loss = train_loss / total_train
        epoch_train_acc = (correct_train / total_train) * 100
        
        # --- 검증 단계 ---
        model.eval()
        val_loss = 0.0
        correct_val = 0
        total_val = 0
        
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                
                val_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total_val += labels.size(0)
                correct_val += predicted.eq(labels).sum().item()
                
        epoch_val_loss = val_loss / total_val
        epoch_val_acc = (correct_val / total_val) * 100
        
        print(f"▶️ Epoch [{epoch+1}/{epochs}] "
              f"Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_acc:.2f}% || "
              f"Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_acc:.2f}%")
        
        if epoch_val_loss < best_val_loss:
            best_val_loss = epoch_val_loss
            torch.save(model.state_dict(), 'best_fall_detection_model.pth')
            print("💾 Best model checkpoint saved!")

# ==========================================
# 6. 메인 런타임 실행부
# ==========================================
if __name__ == '__main__':
    # 본인의 실제 디렉토리 경로에 맞게 적절히 수정하세요.
    TRAIN_FALL_WAV = './training_data/emergency_sound/Training/Source_data'
    TRAIN_FALL_JSON = './training_data/emergency_sound/Training/Labeling_data'
    TRAIN_NOISE_WAV = './training_data/normal_sound/Training/Source_data'
    TRAIN_NOISE_JSON = './training_data/normal_sound/Training/Labeling_data'
    
    VAL_FALL_WAV = './training_data/emergency_sound/Validation/Source_data'
    VAL_FALL_JSON = './training_data/emergency_sound/Validation/Labeling_data'
    VAL_NOISE_WAV = './training_data/normal_sound/Validation/Source_data'
    VAL_NOISE_JSON = './training_data/normal_sound/Validation/Labeling_data'
    
    print("🔍 Loading dataset file paths...")
    t_f_wav, t_f_json, t_f_lbl = load_data_list(TRAIN_FALL_WAV, TRAIN_FALL_JSON, label=1)
    t_n_wav, t_n_json, t_n_lbl = load_data_list(TRAIN_NOISE_WAV, TRAIN_NOISE_JSON, label=0)
    
    train_wavs = t_f_wav + t_n_wav
    train_jsons = t_f_json + t_n_json
    train_labels = t_f_lbl + t_n_lbl
    
    v_f_wav, v_f_json, v_f_lbl = load_data_list(VAL_FALL_WAV, VAL_FALL_JSON, label=1)
    v_n_wav, v_n_json, v_n_lbl = load_data_list(VAL_NOISE_WAV, VAL_NOISE_JSON, label=0)
    
    val_wavs = v_f_wav + v_n_wav
    val_jsons = v_f_json + v_n_json
    val_labels = v_f_lbl + v_n_lbl
    
    train_dataset = AdvancedFallDataset(train_wavs, train_jsons, train_labels)
    val_dataset = AdvancedFallDataset(val_wavs, val_jsons, val_labels)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"📊 Dataset Stats -> Train: {len(train_dataset)}개 | Val: {len(val_dataset)}개")
    
    model = AudioCNN().to(DEVICE)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    print("🚀 Starting training pipeline...")
    train_model(model, train_loader, val_loader, criterion, optimizer, epochs=EPOCHS)
    print("🎉 Training process successfully finished!")