import librosa
import webrtcvad
import numpy as np
import os
import json
import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import StandardScaler

# --------------------------
# 配置路径（请根据实际情况修改）
# --------------------------
# 输入样本路径（人声器声各50条）
HUMAN_VOICE_DIR = "./../resources/test/human"  # 人声样本文件夹（存放FLAC文件）
MACHINE_VOICE_DIR = "./../resources/test/machine"  # 机器声样本文件夹（存放FLAC文件）

# 输出路径（分析结果和模型存储）
ANALYSIS_RESULT_PATH = "./results/analysis_results.csv"  # 分析结果存储路径
FEATURES_SAVE_PATH = "./results/audio_features.npz"  # 特征存储路径
LABELS_SAVE_PATH = "./results/audio_labels.npz"  # 标签存储路径
MODEL_SAVE_PATH = "./results/voice_classifier.joblib"  # 模型存储路径

# 确保输出文件夹存在
os.makedirs(os.path.dirname(ANALYSIS_RESULT_PATH), exist_ok=True)

# --------------------------
# 1. 核心功能函数
# --------------------------
def detect_voice_segments(flac_path, aggressiveness=3):
    """VAD检测：区分说话/非说话片段"""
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

def extract_features(flac_path, segments):
    """提取音频片段特征"""
    audio, sample_rate = librosa.load(flac_path, sr=16000)
    features = []
    segment_info = []
    
    for timestamp, duration, is_speech in segments:
        start_idx = int(timestamp * sample_rate)
        end_idx = int((timestamp + duration) * sample_rate)
        segment_audio = audio[start_idx:end_idx]
        
        # 提取特征
        rms = librosa.feature.rms(y=segment_audio).mean()
        spectral_centroid = librosa.feature.spectral_centroid(y=segment_audio, sr=sample_rate).mean()
        zcr = librosa.feature.zero_crossing_rate(segment_audio).mean()
        spectral_bandwidth = librosa.feature.spectral_bandwidth(y=segment_audio, sr=sample_rate).mean()
        
        features.append([rms, spectral_centroid, zcr, spectral_bandwidth])
        segment_info.append({
            "timestamp": round(timestamp, 2),
            "duration": round(duration, 2),
            "is_speech": is_speech,
            "rms": round(rms, 6),
            "spectral_centroid": round(spectral_centroid, 2)
        })
    
    return np.array(features), segment_info

def process_audio_files(file_dir, label, energy_threshold=0.005):
    """处理指定文件夹下的所有音频文件，返回特征、标签和分析结果"""
    all_features = []
    all_labels = []
    all_analysis = []
    
    # 获取文件夹中所有FLAC文件
    flac_files = [f for f in os.listdir(file_dir) if f.endswith('.flac')]
    print(f"发现{len(flac_files)}个音频文件在{file_dir}")
    
    for file_idx, filename in enumerate(flac_files[:50]):  # 限制最多处理50个文件
        file_path = os.path.join(file_dir, filename)
        print(f"处理第{file_idx+1}/{len(flac_files)}个文件: {filename}")
        
        # 1. VAD检测
        segments = detect_voice_segments(file_path)
        
        # 2. 提取特征
        features, segment_info = extract_features(file_path, segments)
        
        # 3. 标注呼吸/停顿（针对非说话片段）
        for info in segment_info:
            # 标注声音类型（人声/机器声）
            info["audio_type"] = "人声" if label == 0 else "机器声"
            info["audio_label"] = label
            info["filename"] = filename
            
            # 标注呼吸/停顿（针对非说话片段）
            if not info["is_speech"]:
                info["breath_pause_label"] = 1 if info["rms"] > energy_threshold else 0
            else:
                info["breath_pause_label"] = -1  # 说话片段标记为-1
        
        # 4. 收集结果
        all_features.extend(features)
        all_labels.extend([label] * len(features))  # 为每个片段添加声音类型标签
        all_analysis.extend(segment_info)
        
        # 进度提示
        if (file_idx + 1) % 10 == 0:
            print(f"已完成{file_idx+1}个文件处理")
    
    return np.array(all_features), np.array(all_labels), pd.DataFrame(all_analysis)

# --------------------------
# 2. 主流程函数
# --------------------------
def main(energy_threshold=0.005):
    print("=== 开始音频分类流程 ===")
    
    # 步骤1：处理人声样本（标签0）和机器声样本（标签1）
    print("\n=== 处理人声样本 ===")
    human_features, human_labels, human_analysis = process_audio_files(
        HUMAN_VOICE_DIR, label=0, energy_threshold=energy_threshold
    )
    
    print("\n=== 处理机器声样本 ===")
    machine_features, machine_labels, machine_analysis = process_audio_files(
        MACHINE_VOICE_DIR, label=1, energy_threshold=energy_threshold
    )
    
    # 合并两类样本
    all_features = np.vstack([human_features, machine_features])
    all_labels = np.hstack([human_labels, machine_labels])
    all_analysis = pd.concat([human_analysis, machine_analysis], ignore_index=True)
    
    # 步骤2：保存分析结果和特征标签
    print("\n=== 保存分析结果 ===")
    all_analysis.to_csv(ANALYSIS_RESULT_PATH, index=False)
    np.savez(FEATURES_SAVE_PATH, features=all_features)
    np.savez(LABELS_SAVE_PATH, labels=all_labels)
    print(f"分析结果已保存到: {ANALYSIS_RESULT_PATH}")
    print(f"特征数据已保存到: {FEATURES_SAVE_PATH}")
    print(f"标签数据已保存到: {LABELS_SAVE_PATH}")
    print(f"总样本片段数: {len(all_features)}, 其中人声片段: {len(human_features)}, 机器声片段: {len(machine_features)}")
    
    # 检查数据是否平衡
    human_count = np.sum(all_labels == 0)
    machine_count = np.sum(all_labels == 1)
    print(f"类别分布: 人声 {human_count} 个, 机器声 {machine_count} 个")
    if abs(human_count - machine_count) > max(human_count, machine_count) * 0.3:
        print("警告: 类别分布不平衡超过30%，可能影响模型效果")
    
    # 步骤3：模型训练（随机森林）
    print("\n=== 开始模型训练 ===")
    # 特征标准化
    scaler = StandardScaler()
    features_scaled = scaler.fit_transform(all_features)
    
    # 划分训练集和测试集（8:2）
    X_train, X_test, y_train, y_test = train_test_split(
        features_scaled, all_labels, test_size=0.2, random_state=42, stratify=all_labels
    )
    print(f"训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
    
    # 初始化并训练模型
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    print("开始训练...")
    model.fit(X_train, y_train)
    print("训练完成!")
    
    # 步骤4：评估模型（一次epoch的关键指标）
    print("\n=== 模型评估指标 ===")
    # 预测概率和类别
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    
    # 计算关键指标
    auc = roc_auc_score(y_test, y_pred_proba)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    cm = confusion_matrix(y_test, y_pred)
    
    print(f"AUC: {auc:.4f} - 衡量模型区分能力（越接近1越好）")
    print(f"精确率(Precision): {precision:.4f} - 预测为机器声的样本中实际为机器声的比例")
    print(f"召回率(Recall): {recall:.4f} - 实际为机器声的样本中被正确预测的比例")
    print(f"F1分数: {f1:.4f} - 精确率和召回率的调和平均（综合评价指标）")
    print("混淆矩阵:")
    print(f"         预测为0(人声)  预测为1(机器声)")
    print(f"实际为0(人声)    {cm[0][0]}           {cm[0][1]}")
    print(f"实际为1(机器声)  {cm[1][0]}           {cm[1][1]}")
    
    # 步骤5：保存模型
    joblib.dump({
        "model": model,
        "scaler": scaler,
        "label_map": {0: "人声", 1: "机器声"},
        "feature_names": ["RMS能量", "频谱重心", "零交叉率", "频谱带宽"]
    }, MODEL_SAVE_PATH)
    print(f"\n模型已保存到: {MODEL_SAVE_PATH}")
    print("=== 音频分类流程完成 ===")

# --------------------------
# 3. 执行入口
# --------------------------
if __name__ == "__main__":
    # 可根据需要调整能量阈值
    main(energy_threshold=0.005)
