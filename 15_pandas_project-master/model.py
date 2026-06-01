import os
import torch
import torch.nn as nn
import torchaudio.transforms as T
import soundfile as sf

# 환경 설정 (학습 때와 일치해야 함)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TARGET_SR = 16000
DURATION = 4       
NUM_SAMPLES = TARGET_SR * DURATION

# ==========================================
# 1. 모델 아키텍처 정의 (학습 때 구조와 100% 일치해야 함)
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
            nn.Linear(128, 2)  # 0: 일상소음, 1: 낙상
        )

    def forward(self, x):
        x = self.conv_layers(x)
        x = self.adaptive_pool(x)
        x = torch.flatten(x, 1)
        x = self.fc_layers(x)
        return x

# ==========================================
# 2. 저장된 모델 가중치(.pth) 로드 함수
# ==========================================
def load_model(weight_path='best_fall_detection_model.pth'):
    model = AudioCNN().to(DEVICE)
    
    # 가중치 파일 로드 및 모델에 이식
    model.load_state_dict(torch.load(weight_path, map_location=DEVICE))
    
    # ⚠️ [매우 중요] 모델을 평가(추론) 모드로 전환
    # Dropout이나 BatchNorm 레이어가 학습 모드가 아닌 평가 모드로 고정됩니다.
    model.eval()
    
    print("🎯 성공적으로 모델을 로드했습니다!")
    return model

# ==========================================
# 3. 새로운 음성 파일 전처리 및 예측 함수
# ==========================================
def predict_fall(model, wav_path):
    # 1. 오디오 파일 읽기
    speech, sr = sf.read(wav_path)
    
    # 파이토치용 텐서 규격 변환
    if len(speech.shape) == 1:
        waveform = torch.tensor(speech, dtype=torch.float32).unsqueeze(0)
    else:
        waveform = torch.tensor(speech, dtype=torch.float32).T
        
    # 2. 모노 변환
    if waveform.shape[0] > 1:
        waveform = torch.mean(waveform, dim=0, keepdim=True)
        
    # 3. 리샘플링 (16kHz)
    if sr != TARGET_SR:
        resample = T.Resample(orig_freq=sr, new_freq=TARGET_SR)
        waveform = resample(waveform)
        
    # 4. 길이 맞추기 (4초)
    if waveform.shape[1] > NUM_SAMPLES:
        waveform = waveform[:, :NUM_SAMPLES]
    elif waveform.shape[1] < NUM_SAMPLES:
        pad_len = NUM_SAMPLES - waveform.shape[1]
        waveform = torch.nn.functional.pad(waveform, (0, pad_len))
        
    # GPU 전처리 모듈 선언 및 이동
    mel_spectrogram = T.MelSpectrogram(sample_rate=TARGET_SR, n_fft=1024, hop_length=512, n_mels=64).to(DEVICE)
    amplitude_to_db = T.AmplitudeToDB().to(DEVICE)
    
    # 5. 멜-스펙트로그램 변환
    waveform = waveform.to(DEVICE)
    mel = mel_spectrogram(waveform)
    mel_db = amplitude_to_db(mel)  # 형태: (1, 64, 피처 길이)
    
    # 6. ⚠️ 배치(Batch) 차원 추가
    # 딥러닝 모델은 항상 데이터 여러 개를 묶은 배치 형태(Batch, Channel, H, W)를 원합니다.
    # 단 하나의 파일을 예측하더라도 맨 앞에 1차원을 억지로 추가해 주어야 합니다.
    mel_db = mel_db.unsqueeze(0)  # 형태: (1, 1, 64, 피처 길이)
    
    # 7. 모델 추론
    with torch.no_grad():  # 불필요한 미분 계산을 꺼서 메모리와 속도 절약
        outputs = model(mel_db)
        
        # 소프트맥스를 통과시켜 각 라벨별 확률 계산
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted = torch.max(probabilities, dim=1)
        
    return predicted.item(), confidence.item()

# ==========================================
# 4. 실제 테스트 실행부
# ==========================================
if __name__ == '__main__':
    # 가중치 파일 경로
    MODEL_PATH = './best_fall_detection_model.pth'
    
    # 🔮 테스트해보고 싶은 새로운 음성 파일 경로를 적어주세요
    TEST_WAV_PATH = './training_data/emergency_sound/Training/Source_data/10.낙상_1263469_label.wav' 
    
    # 모델 로드
    fall_detector = load_model(MODEL_PATH)
    
    # 예측 수행
    if os.path.exists(TEST_WAV_PATH):
        label_idx, confidence_score = predict_fall(fall_detector, TEST_WAV_PATH)
        
        # 결과 맵핑
        labels_map = {0: "일상 소음 (Normal)", 1: "🚨 낙상 사고 발생 (FALL!)"}
        
        print("\n================ 추론 결과 ================")
        print(f"🔊 분석 파일: {os.path.basename(TEST_WAV_PATH)}")
        print(f"🔮 예측 판단: {labels_map[label_idx]}")
        print(f"📈 신뢰도(확률): {confidence_score * 100:.2f}%")
        print("===========================================")
    else:
        print(f"❌ 테스트할 파일이 경로에 없습니다: {TEST_WAV_PATH}")