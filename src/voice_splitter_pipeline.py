import numpy as np
import pandas as pd
import librosa
import os
import time
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (roc_auc_score, precision_score, recall_score,
                             f1_score, precision_recall_curve, auc)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def extract_basic_features(audio, sr):
    """提取RMS、频谱重心、ZCR三个原始特征"""
    rms = librosa.feature.rms(y=audio).mean()
    spectral_centroid = librosa.feature.spectral_centroid(
        y=audio, sr=sr).mean()
    zcr = librosa.feature.zero_crossing_rate(audio).mean()
    return np.array([rms, spectral_centroid, zcr])


def load_original_data(human_dir, machine_dir):
    """加载原始数据"""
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
                    seg = audio[i:i + segment_length]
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
                    seg = audio[i:i + segment_length]
                    if len(seg) < segment_length:
                        continue
                    machine_feats.append(extract_basic_features(seg, sr))
            except Exception as e:
                print(f"处理文件{file}出错: {e}")

    # 合并特征和标签（保留原始不平衡比例）
    X = np.vstack([human_feats, machine_feats]) if (
        human_feats and machine_feats) else np.array([])
    y = np.hstack([np.zeros(len(human_feats)), np.ones(len(machine_feats))]) if (
        human_feats and machine_feats) else np.array([])

    if len(X) == 0:
        print("警告：未加载到有效数据，请检查文件路径和格式")
    else:
        print(f"原始数据加载完成 | 人声样本: {len(human_feats)}")
        print(f"| 机器声样本: {len(machine_feats)}")
        print(f"| 样本比例：{len(human_feats)}: {len(machine_feats)}")
    return X, y


def train_one_round(human_dir, machine_dir, log_file, n_estimators=50, test_size=0.2):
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
    # y_pred = model.predict(X_val_scaled)
    y_pred = (y_pred_proba >= 0.4).astype(int)
    try:
        # 提取精确率和召回率（只取前两个值，第三个是阈值，无用）
        precision, recall, _ = precision_recall_curve(y_val, y_pred_proba)
    # 检查是否有足够的点计算面积（至少2个点）
        if len(recall) < 2 or len(precision) < 2:
            auc_pr = 0.5  # 极端情况：默认随机水平
            print("警告：PR-AUC计算数据不足，已设为0.5")
        else:
            # 正确顺序：x=recall，y=precision
            auc_pr = round(auc(recall, precision), 4)
    except Exception as e:
        auc_pr = 0.5
        print(f"PR-AUC计算出错：{str(e)}，已设为0.5")
    # 计算核心指标
    metrics = {
        "round": 3,  # 训练轮次）
        "n_estimators": 100,  # 树数量
        "threshold": 0.4,  # 当前用的分类阈值（重点！之前没记录）
        "feature_count": 5,  # 用的特征数量（5个：RMS+频谱重心+ZCR+频谱滚降点+MFCC）
        "feature_names": "RMS,频谱重心,ZCR,频谱滚降点,MFCC均值",  # 具体用了哪些特征
        "train_ratio_human": f"{(y_train == 0).sum()}: {(y_train == 1).sum()}",
        "val_ratio_human": f"{(y_val == 0).sum()}: {(y_val == 1).sum()}",
        "auc_roc": round(roc_auc_score(y_val, y_pred_proba), 4),
        "auc_pr": round(auc(recall, precision), 4),
        "precision_machine": round(precision_score(y_val, y_pred), 4),
        "recall_machine": round(recall_score(y_val, y_pred), 4),
        "f1_machine": round(f1_score(y_val, y_pred), 4),
        "train_time_sec": round(train_duration, 2),
        "train_date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "adjustment_note": "加MFCC特征，阈值0.4，100棵树"  # 下次优化核心特征
    }
    # metrics = {
    # "round": 3,
    # "n_estimators": n_estimators,
    # "train_samples": len(X_train),
    # "val_samples": len(X_val),
    # "train_ratio_human": f"{(y_train==0).sum()}:{(y_train==1).sum()}",
    # "val_ratio_human": f"{(y_val==0).sum()}:{(y_val==1).sum()}",
    # "auc_roc": round(roc_auc_score(y_val, y_pred_proba), 4),
#        "auc_pr": round(auc(*precision_recall_curve(y_val, y_pred_proba)), 4),
    # 计算 auc_pr
    # "auc_pr": round(auc(recall, precision), 4), # 注意 auc 通常传入 (x=recall, y=precision)
    # "precision_machine": round(precision_score(y_val, y_pred), 4),
    # "recall_machine": round(recall_score(y_val, y_pred), 4),
    # "f1_machine": round(f1_score(y_val, y_pred), 4),
    # "train_time_sec": round(train_duration, 2),
    # "train_date": time.strftime("%Y-%m-%d %H:%M:%S")
    # }
    # 训练完成后，保存“模型+标准化器”（打包成字典，方便后续加载）
    model_save_path = "./final_voice_classifier.joblib"  # 模型保存路径
    joblib.dump(
        {
            "model": model,  # 训练好的随机森林模型（100棵树）
            "scaler": scaler,  # 训练时用的标准化器（必须和训练时一致）
            "threshold": 0.4,  # 当前最优分类阈值（避免后续忘记）
            # 用的特征列表
            "feature_names": ["RMS能量", "频谱重心", "ZCR", "频谱滚降点", "MFCC均值"]
        },
        model_save_path
    )
    print(f"模型已保存到: {model_save_path}")
    print(f"保存内容：随机森林模型（100棵树）+ 标准化器 + 最优阈值（0.4）")

    # 保存日志
    log_df = pd.DataFrame([metrics])
    header_needed = not os.path.exists(LOG_FILE)  # 判断文件是否存在，不存在则写表头
    log_df.to_csv(LOG_FILE, mode="a", header=header_needed, index=False)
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
    model, metrics = train_one_round(
        human_dir=HUMAN_DIR,
        machine_dir=MACHINE_DIR,
        log_file=LOG_FILE,
        n_estimators=N_ESTIMATORS
    )

    # 输出结果
    if metrics:
        print("\n=== 训练关键结果 ===")
        print(f"激活的树数量: {metrics['n_estimators']}棵")
        print(f"原始数据比例（训练集）: 人声: 机器声 = {metrics['train_ratio_human']}")
        print(f"核心指标：")
        print(f"  机器声召回率: {metrics['recall_machine']}（越高越好，避免漏检）")
        print(f"  PR-AUC: {metrics['auc_pr']}（少数类识别精度）")
        print(f"  ROC-AUC: {metrics['auc_roc']}（整体区分能力）")
        print(f"  训练耗时: {metrics['train_time_sec']}秒")
        print(f"机器声精确率: {metrics['precision_machine']}（越高越好，避免误判人声）")
    else:
        print("训练未完成，请检查配置和数据")
