import librosa
import webrtcvad
import numpy as np
from pydub import AudioSegment
import os


def detect_voice_segments(flac_path, aggressiveness=3):
    """
    检测FLAC音频中的语音片段和停顿片段
    
    参数:
        flac_path: FLAC音频文件路径
        aggressiveness: 检测 aggressiveness (0-3)，值越高检测越严格
    
    返回:
        包含语音片段和停顿片段的列表，每个元素是(timestamp, duration, is_speech)
    """
    # 加载FLAC文件（转换为16kHz，webrtcvad要求的采样率）
    audio, sample_rate = librosa.load(flac_path, sr=16000)
    
    # 将音频数据从浮点数（-1.0~1.0）转换为16位整数（webrtcvad要求格式）
    audio = (audio * 32767).astype(np.int16)
    
    # 初始化VAD（语音活动检测器）
    vad = webrtcvad.Vad(aggressiveness)
    
    # 定义帧长（支持10/20/30毫秒，此处用30ms平衡精度与效率）
    frame_duration_ms = 30
    frame_length = int(sample_rate * frame_duration_ms / 1000)
    # 按帧长分割音频，避免最后一帧长度不足
    frames = [audio[i:i+frame_length] for i in range(0, len(audio), frame_length)]
    
    # 补齐最后一帧（确保长度与其他帧一致）
    if len(frames[-1]) < frame_length:
        frames[-1] = np.pad(frames[-1], (0, frame_length - len(frames[-1])), mode='constant')
    
    # 逐帧检测是否为语音
    is_speech_list = []
    for frame in frames:
        # 转换为字节流格式（webrtcvad要求输入）
        frame_bytes = frame.tobytes()
        # 检测当前帧是否为语音，结果存入列表
        is_speech_list.append(vad.is_speech(frame_bytes, sample_rate))
    
    # 合并连续的语音/停顿片段（避免输出过多细碎帧）
    segments = []
    if not is_speech_list:  # 处理空音频的极端情况
        return segments
    
    # 初始化第一个片段的状态
    current_is_speech = is_speech_list[0]
    start_timestamp = 0.0  # 片段起始时间（秒）
    frame_duration_sec = frame_duration_ms / 1000  # 单帧时长（秒）
    
    # 遍历后续所有帧，检测状态变化（语音→停顿 或 停顿→语音）
    for frame_idx, is_speech in enumerate(is_speech_list[1:], 1):
        if is_speech != current_is_speech:
            # 计算当前片段的持续时间
            segment_duration = (frame_idx * frame_duration_sec) - start_timestamp
            # 保存当前片段（起始时间、持续时间、是否为语音）
            segments.append((start_timestamp, segment_duration, current_is_speech))
            # 更新状态，开始记录新片段
            start_timestamp = frame_idx * frame_duration_sec
            current_is_speech = is_speech
    
    # 保存最后一个片段（循环结束后未处理的尾部片段）
    final_duration = (len(is_speech_list) * frame_duration_sec) - start_timestamp
    segments.append((start_timestamp, final_duration, current_is_speech))
    
    return segments


def main():
    # -------------------------- 配置项 --------------------------
    # 替换为你的FLAC文件路径（相对路径或绝对路径均可）
    FLAC_FILE_PATH = "../resources/test/1272/128104/128104_0001.flac"
    # ------------------------------------------------------------
    
    # 检查文件是否存在
    if not os.path.exists(FLAC_FILE_PATH):
        print(f"错误: FLAC文件不存在 → {FLAC_FILE_PATH}")
        return
    
    # 执行语音片段检测
    voice_segments = detect_voice_segments(FLAC_FILE_PATH, aggressiveness=3)
    
    # 格式化输出检测结果
    print("语音活动检测结果:")
    print(f"{'时间戳(秒)':<12} | {'持续时间(秒)':<12} | 状态")
    print("-" * 40)
    for timestamp, duration, is_speech in voice_segments:
        status = "说话" if is_speech else "停顿"
        print(f"{timestamp:.2f}{'':<6} | {duration:.2f}{'':<6} | {status}")


# 脚本入口（直接运行时执行）
if __name__ == "__main__":
    main()