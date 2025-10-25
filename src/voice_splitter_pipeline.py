import numpy as np
import pandas as pd
import librosa
import os
import time
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, precision_score, recall_score, 
                             f1_score, precision_recall_curve, auc)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

def extract_basic_features(audio, sr):
    """提取RMS、频谱重心、ZCR三个原始特征"""
    rms = librosa.feature.rms(y=audio).mean()
    spectral_centroid = librosa.feature.spectral_centroid(y=audio, sr=sr).mean()
    zcr = librosa.feature.zero_crossing_rate(audio).mean()
    return np.array([rms, spectral_centroid, zcr])

def load_original_data(human_dir, machine_dir):
    """加载原始数据，保留原始不平衡分布"""
    # 加载人声（label=0）
    human_feats = []
    for file in os.listdir(human_dir):
        if file.endswith(".flac"):
            file_path = os.path.join(human_dir, file)
            try:
                audio, sr = librosa.load(file_path, sr=16000)
                # 按1秒分割为片段（保留原始音频的时间结构）
                segment_length = 16000  # 16000采样点=1秒
                for i in range(0, len(audio), segment_length):
                    seg = audio[i:i+segment_length]
                    if len(seg) < segment_length:  # 跳过不足1秒的片段
                        continue
                    human_feats.append(extract_basic_features(seg, sr))
            except Exception as e:
                print(f"处理文件{file}出错: {e}")
    
    # 加载机器声（label=1）
    machine_feats = []
    for file in os.listdir(machine_dir):
        if file.endswith(".flac"):
            file_path = os.path.join(machine_dir, file)
            try:
                audio, sr = librosa.load(file_path, sr=16000)
                segment_length = 16000
                for i in range(0, len(audio), segment_length):
                    seg = audio[i:i+segment_length]
                    if len(seg) < segment_length:
                        continue
                    machine_feats.append(extract_basic_features(seg, sr))
            except Exception as e:
                print(f"处理文件{file}出错: {e}")
    
    # 合并特征和标签（保留原始不平衡比例）
    X = np.vstack([human_feats, machine_feats]) if (human_feats and machine_feats) else np.array([])
    y = np.hstack([np.zeros(len(human_feats)), np.ones(len(machine_feats))]) if (human_feats and machine_feats) else np.array([])
    
    if len(X) == 0:
        print("警告：未加载到有效数据，请检查文件路径和格式")
    else:
        print(f"原始数据加载完成 | 人声样本: {len(human_feats)} | 机器声样本: {len(machine_feats)} | 比例: {len(human_feats)}:{len(machine_feats)}")
    return X, y

def train_first_round(human_dir, machine_dir, log_file, n_estimators=50, test_size=0.2):
    # 加载数据
    X, y = load_original_data(human_dir, machine_dir)
    if len(X) == 0:
        return None, None
    
    # 划分训练集和验证集（保持原始比例）
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    print(f"训练集: {len(X_train)}样本 | 验证集: {len(X_val)}样本（均保持原始比例）")
    
    # 特征标准化
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # 初始化随机森林
    model = RandomForestClassifier(
        n_estimators=n_estimators,
        bootstrap=True,
        max_samples=0.8,
        random_state=42,
        oob_score=False
    )
    
    # 训练模型
    start_time = time.time()
    model.fit(X_train_scaled, y_train)
    train_duration = time.time() - start_time
    
    # 预测并计算指标
    y_pred_proba = model.predict_proba(X_val_scaled)[:, 1]
    #y_pred = model.predict(X_val_scaled)
    y_pred = (y_pred_proba >= 0.4).astype(int) 
    precision, recall, thresholds = precision_recall_curve(y_val, y_pred_proba)  # 也可以用 _ 忽略 thresholds
    # 计算核心指标
    metrics = {
        "round": 3,
        "n_estimators": n_estimators,
        "train_samples": len(X_train),
        "val_samples": len(X_val),
        "train_ratio_human": f"{(y_train==0).sum()}:{(y_train==1).sum()}",
        "val_ratio_human": f"{(y_val==0).sum()}:{(y_val==1).sum()}",
        "auc_roc": round(roc_auc_score(y_val, y_pred_proba), 4),
#        "auc_pr": round(auc(*precision_recall_curve(y_val, y_pred_proba)), 4),
        # 计算 auc_pr
        "auc_pr": round(auc(recall, precision), 4), # 注意 auc 通常传入 (x=recall, y=precision)
        "precision_machine": round(precision_score(y_val, y_pred), 4),
        "recall_machine": round(recall_score(y_val, y_pred), 4),
        "f1_machine": round(f1_score(y_val, y_pred), 4),
        "train_time_sec": round(train_duration, 2),
        "train_date": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # 保存日志
    log_df = pd.DataFrame([metrics])
    log_df.to_csv(log_file, mode="w", header=True, index=False)
    print(f"训练日志已保存到: {log_file}")
    
    return model, metrics

if __name__ == "__main__":
    # 配置参数（请根据实际情况修改）
    HUMAN_DIR = "./../resources/test/human/"
    MACHINE_DIR = "./../resources/test/machine/"
    LOG_FILE = "./training_logs.csv"
    N_ESTIMATORS = 100  # 第一次训练激活50棵树，第三次训练激活100棵树
    
    # 创建数据目录（如果不存在）
    os.makedirs(HUMAN_DIR, exist_ok=True)
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    
    # 执行训练
    print("=== 开始训练 ===")
    model, metrics = train_first_round(
        human_dir=HUMAN_DIR,
        machine_dir=MACHINE_DIR,
        log_file=LOG_FILE,
        n_estimators=N_ESTIMATORS
    )
    
    # 输出结果
    if metrics:
        print("\n=== 训练关键结果 ===")
        print(f"激活的树数量: {metrics['n_estimators']}棵")
        print(f"原始数据比例（训练集）: 人声:机器声 = {metrics['train_ratio_human']}")
        print(f"核心指标：")
        print(f"  机器声召回率: {metrics['recall_machine']}（越高越好，避免漏检）")
        print(f"  PR-AUC: {metrics['auc_pr']}（少数类识别精度）")
        print(f"  ROC-AUC: {metrics['auc_roc']}（整体区分能力）")
        print(f"  训练耗时: {metrics['train_time_sec']}秒")
        print(f"机器声精确率: {metrics['precision_machine']}（越高越好，避免误判人声）")
    else:
        print("训练未完成，请检查配置和数据")
    