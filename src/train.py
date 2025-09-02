from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
import torch, torchaudio, os, glob

device = 'cuda' if torch.cuda.is_available() else 'cpu'

# 1. 主干（冻结也可）
backbone = ECAPA_TDNN(input_size=80, lin_neurons=192).to(device)
classifier = torch.nn.Linear(192, 2).to(device)

# 2. 数据加载（FFmpeg 已把音频转成 16kHz wav）
def load(path):
    wav, sr = torchaudio.load(path)
    wav = torchaudio.functional.resample(wav, sr, 16000)
    feats = torchaudio.compliance.kaldi.fbank(wav, num_mel_bins=80)
    return feats.unsqueeze(0).to(device)

optimizer = torch.optim.Adam(classifier.parameters(), 1e-3)
criterion = torch.nn.CrossEntropyLoss()

for epoch in range(10):
    for wav_path in glob.glob('dataset/*/*.wav'):
        label = 0 if 'human' in wav_path else 1
        feats = load(wav_path)
        emb = backbone(feats).mean(dim=1)   # (1,192)
        logits = classifier(emb)
        loss = criterion(logits, torch.tensor([label]).to(device))
        loss.backward(); optimizer.step(); optimizer.zero_grad()