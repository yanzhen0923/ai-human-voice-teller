import librosa
import webrtcvad
import numpy as np
import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, precision_score, recall_score, 
                             f1_score, confusion_matrix, precision_recall_curve, auc)
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE  # 新增：SMOTE过采样库

# --------------------------
# 配置路径（请根据实际情况修改）
# --------------------------
HUMAN_VOICE_DIR = "./../resources/test/human/"  # 人声样本文件夹
MACHINE_VOICE_DIR = "./../resources/test/machine/"  # 机器声样本文件夹
ANALYSIS_RESULT_PATH = "./results/analysis_results.csv"
FEATURES_SAVE_PATH = "./results/audio_features.npz"
LABELS_SAVE_PATH = "./results/audio_labels.npz"
MODEL_SAVE_PATH = "./results/voice_classifier.joblib"
os.makedirs(os.path.dirname(ANALYSIS_RESULT_PATH), exist_ok=True)

# --------------------------
# 1. 核心功能函数（新增数据增强和特征微调）
# --------------------------
def detect_voice_segments(flac_path, aggressiveness=3):
    """VAD检测：区分说话/非说话片段（复用原有逻辑）"""
    audio, sample_rate = librosa.load(flac_path, sr=16000)
    audio = (audio * 32767).astype(np.int16)
    vad = webrtcvad.Vad(aggressiveness)
    
    frame_duration_ms = 30
    frame_length = int(sample_rate * frame_duration_ms / 1000)
    frames = [audio[i:i+frame_length] for i in range(0, len(audio), frame_length)]
    if len(frames[-1]) < frame_length:
        frames[-1] = np.pad(frames[-1], (0, frame_length - len(frames[-1])), mode='constant')
    
    is_speech = [vad.is_speech(frame.tobytes(), sample_rate) for frame in frames]
    
    segments = []
    if not is_speech:
        return segments
    current_speech = is_speech[0]
    start_time = 0.0
    frame_duration = frame_duration_ms / 1000
    for i, speech in enumerate(is_speech[1:], 1):
        if speech != current_speech:
            duration = i * frame_duration - start_time
            segments.append((start_time, duration, current_speech))
            start_time = i * frame_duration
            current_speech = speech
    duration = len(is_speech) * frame_duration - start_time
    segments.append((start_time, duration, current_speech))
    return segments

def audio_augmentation(audio, sr=16000):
    """音频增强：为机器声生成变体（加噪声+变调）"""
    augmented = []
    # ① 加噪声（0.005倍随机噪声，避免掩盖原始特征）
    noisy = audio + 0.005 * np.random.randn(len(audio))
    augmented.append(noisy)
    # ② 变调（升高2个半音，保留机器声频谱特征）
    pitched = librosa.effects.pitch_shift(audio, sr=sr, n_steps=2)
    augmented.append(pitched)
    return augmented  # 返回2个增强变体

def extract_features(audio, sample_rate):
    # 原有特征：RMS、频谱重心、ZCR
    rms = librosa.feature.rms(y=audio).mean()
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sample_rate).mean()
    zcr = librosa.feature.zero_crossing_rate(audio).mean()
    
    # 新增特征1：频谱滚降点（spectral_rolloff）
    spectral_rolloff = librosa.feature.spectral_rolloff(y=audio, sr=sample_rate).mean()
    
    # 新增特征2：MFCC（取13维的均值）
    mfcc = librosa.feature.mfcc(y=audio, sr=sample_rate, n_mfcc=13).mean(axis=1)  # 13维→取均值为标量
    
    # 合并所有特征（共6维：原有3维+新增3维）
    return np.array([rms, spectral_centroid, zcr, spectral_rolloff, mfcc.mean()])

def process_audio_files(file_dir, label, energy_threshold=0.005, is_machine=False):
    # 处理音频文件：对机器声额外做增强和特征微调
    all_features = []
    all_labels = []
    all_analysis = []
    
    flac_files = [f for f in os.listdir(file_dir) if f.endswith('.flac')]
    print(f"发现{len(flac_files)}个音频文件在{file_dir}")
    
    for file_idx, filename in enumerate(flac_files[:50]):  # 处理前50个文件
        file_path = os.path.join(file_dir, filename)
        print(f"处理第{file_idx+1}/{len(flac_files)}个文件: {filename}")
        
        # 加载原始音频
        audio, sr = librosa.load(file_path, sr=16000)
        # 对机器声做音频增强（生成2个变体）
        audios_to_process = [audio]
        if is_machine:  # 仅对机器声增强
            augmented_audios = audio_augmentation(audio, sr)
            audios_to_process.extend(augmented_audios)  # 原始+2个增强=3个音频
        
        # 处理原始音频和增强音频
        for audio_idx, audio in enumerate(audios_to_process):
            # 对增强音频标记来源（方便分析）
            audio_type = "原始" if audio_idx == 0 else f"增强_{audio_idx}"
            
            # VAD检测片段
            segments = detect_voice_segments_from_audio(audio, sr)  # 复用VAD逻辑（见下方函数）
            
            # 提取每个片段的特征
            for timestamp, duration, is_speech in segments:
                start_idx = int(timestamp * sr)
                end_idx = int((timestamp + duration) * sr)
                segment_audio = audio[start_idx:end_idx]
                if len(segment_audio) == 0:
                    continue
                
                # 提取特征
                features = extract_features(segment_audio, sr)
                
                # 对机器声片段做特征微调（仅对相似特征的片段）
                if is_machine and not is_speech:  # 非说话的机器声片段
                    # 随机微调特征（RMS±0.001，频谱重心±50Hz）
                    features[0] += np.random.uniform(-0.001, 0.001)  # RMS微调
                    features[1] += np.random.uniform(-50, 50)  # 频谱重心微调
                
                # 记录分析信息
                info = {
                    "filename": filename,
                    "audio_type": audio_type,
                    "timestamp": round(timestamp, 2),
                    "duration": round(duration, 2),
                    "is_speech": is_speech,
                    "rms": round(features[0], 6),
                    "spectral_centroid": round(features[1], 2),
                    "label": label
                }
                all_analysis.append(info)
                all_features.append(features)
                all_labels.append(label)
        
        if (file_idx + 1) % 10 == 0:
            print(f"已完成{file_idx+1}个文件处理")
    
    return np.array(all_features), np.array(all_labels), pd.DataFrame(all_analysis)

def detect_voice_segments_from_audio(audio, sample_rate=16000, aggressiveness=3):
    # 从音频数据（而非文件）中检测片段（适配增强后的音频）
    audio = (audio * 32767).astype(np.int16)
    vad = webrtcvad.Vad(aggressiveness)
    
    frame_duration_ms = 30
    frame_length = int(sample_rate * frame_duration_ms / 1000)
    frames = [audio[i:i+frame_length] for i in range(0, len(audio), frame_length)]
    if len(frames[-1]) < frame_length:
        frames[-1] = np.pad(frames[-1], (0, frame_length - len(frames[-1])), mode='constant')
    
    is_speech = [vad.is_speech(frame.tobytes(), sample_rate) for frame in frames]
    
    segments = []
    if not is_speech:
        return segments
    current_speech = is_speech[0]
    start_time = 0.0
    frame_duration = frame_duration_ms / 1000
    for i, speech in enumerate(is_speech[1:], 1):
        if speech != current_speech:
            duration = i * frame_duration - start_time
            segments.append((start_time, duration, current_speech))
            start_time = i * frame_duration
            current_speech = speech
    duration = len(is_speech) * frame_duration - start_time
    segments.append((start_time, duration, current_speech))
    return segments

# --------------------------
# 2. 主流程函数（集成SMOTE过采样和PR-AUC指标）
# --------------------------
def main(energy_threshold=0.005):
    print("=== 开始音频分类流程（含数据平衡+特征优化） ===")
    
    # 步骤1：处理人声（label=0）和机器声（label=1，启用增强）
    print("\n=== 处理人声样本 ===")
    human_features, human_labels, human_analysis = process_audio_files(
        HUMAN_VOICE_DIR, label=0, energy_threshold=energy_threshold, is_machine=False
    )
    
    print("\n=== 处理机器声样本（含增强） ===")
    machine_features, machine_labels, machine_analysis = process_audio_files(
        MACHINE_VOICE_DIR, label=1, energy_threshold=energy_threshold, is_machine=True  # 机器声启用增强
    )
    
    # 合并原始数据
    all_features = np.vstack([human_features, machine_features])
    all_labels = np.hstack([human_labels, machine_labels])
    all_analysis = pd.concat([human_analysis, machine_analysis], ignore_index=True)
    
    # 步骤2：SMOTE过采样（平衡数据）
    print("\n=== 应用SMOTE过采样平衡数据 ===")
    smote = SMOTE(random_state=42)
    all_features_resampled, all_labels_resampled = smote.fit_resample(all_features, all_labels)
    print(f"过采样前：人声{np.sum(all_labels==0)}个，机器声{np.sum(all_labels==1)}个")
    print(f"过采样后：人声{np.sum(all_labels_resampled==0)}个，机器声{np.sum(all_labels_resampled==1)}个")
    
    # 保存分析结果
    all_analysis.to_csv(ANALYSIS_RESULT_PATH, index=False)
    np.savez(FEATURES_SAVE_PATH, features=all_features_resampled)
    np.savez(LABELS_SAVE_PATH, labels=all_labels_resampled)
    print(f"分析结果已保存到: {ANALYSIS_RESULT_PATH}")
    
    # 步骤3：模型训练（随机森林）
    print("\n=== 开始模型训练 ===")
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(all_features_resampled)
    
    # 划分训练集和测试集
    X_train, X_test, y_train, y_test = train_test_split(
        features_scaled, all_labels_resampled, test_size=0.2, random_state=42, stratify=all_labels_resampled
    )
    print(f"训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
    
    # 训练模型
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    print("训练完成!")
    
    # 步骤4：评估（新增PR-AUC指标）
    print("\n=== 模型评估指标 ===")
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    # 原有指标
    auc_roc = roc_auc_score(y_test, y_pred_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    # 新增指标：PR-AUC（Precision-Recall曲线下面积）
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_pred_proba)
    auc_pr = auc(recall_curve, precision_curve)
    
    # 打印所有指标
    print(f"AUC(ROC): {auc_roc:.4f} - 整体区分能力")
    print(f"AUC(PR): {auc_pr:.4f} - 对少数类（机器声）的识别精度（更可信）")
    print(f"精确率: {precision:.4f} - 预测机器声的准确率")
    print(f"召回率: {recall:.4f} - 实际机器声的识别率")
    print(f"F1分数: {f1:.4f} - 综合评价")
    print("混淆矩阵:")
    print(f"         预测为人声  预测为机器声")
    print(f"实际为人声    {cm[0][0]}           {cm[0][1]}")
    print(f"实际为机器声  {cm[1][0]}           {cm[1][1]}")
    
    # 保存模型
    joblib.dump({
        "model": model,
        "scaler": scaler,
        "label_map": {0: "人声", 1: "机器声"},
        "feature_names": ["RMS", "频谱重心", "ZCR", "频谱滚降点", "MFCC均值"]
    }, MODEL_SAVE_PATH)
    print(f"\n模型已保存到: {MODEL_SAVE_PATH}")
    print("=== 流程完成 ===")

# --------------------------
# 3. 执行入口
# --------------------------
if __name__ == "__main__":
    main(energy_threshold=0.005)
