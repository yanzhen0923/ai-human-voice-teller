# 注意：运行前需解决 pydub 依赖的 ffmpeg 环境（见下方注释）
import librosa
import webrtcvad
import numpy as np
from pydub import AudioSegment
import os

# 解决 pydub RuntimeWarning 方案：
# 1. Windows：下载 ffmpeg 压缩包（https://ffmpeg.org/download.html#build-windows），解压后将 bin 目录添加到系统环境变量 PATH
# 2. Linux：执行 sudo apt-get install ffmpeg
# 3. Mac：执行 brew install ffmpeg


def detect_voice_segments(flac_path, aggressiveness=3):
    """
    检测FLAC音频中的语音片段和停顿片段
    
    参数:
        flac_path: FLAC音频文件路径
        aggressiveness: 检测 aggressiveness (0-3)，值越高检测越严格
    
    返回:
        包含语音片段和停顿片段的列表，每个元素是(timestamp, duration, is_speech)
    """
    # 加载FLAC文件，转换为16kHz（webrtcvad要求输入采样率为16kHz）
    audio, sample_rate = librosa.load(flac_path, sr=16000)
    
    # 将音频数据从浮点数（-1.0~1.0）转换为16位整数（webrtcvad要求输入格式）
    audio = (audio * 32767).astype(np.int16)
    
    # 初始化VAD（语音活动检测）对象
    vad = webrtcvad.Vad(aggressiveness)
    
    # 定义帧长（webrtcvad仅支持10/20/30毫秒帧长，此处选30毫秒以平衡精度和效率）
    frame_duration_ms = 30
    frame_length = int(sample_rate * frame_duration_ms / 1000)
    # 按帧长分割音频，生成帧列表
    frames = [audio[i:i+frame_length] for i in range(0, len(audio), frame_length)]
    
    # 处理最后一帧：若长度不足帧长，用0填充（避免VAD检测报错）
    if len(frames[-1]) < frame_length:
        frames[-1] = np.pad(frames[-1], (0, frame_length - len(frames[-1])), mode='constant')
    
    # 对每个帧执行VAD检测，判断是否为语音
    is_speech = []
    for frame in frames:
        # 将帧数据转换为字节流（webrtcvad要求输入格式）
        frame_bytes = frame.tobytes()
        # 检测当前帧是否为语音，结果存入列表
        is_speech.append(vad.is_speech(frame_bytes, sample_rate))
    
    # 合并连续的语音/停顿片段（避免输出大量零散帧结果）
    segments = []
    if not is_speech:  # 若音频为空，返回空列表
        return segments
    
    current_speech = is_speech[0]  # 初始状态（语音/停顿）
    start_time = 0.0  # 片段起始时间（秒）
    frame_duration = frame_duration_ms / 1000  # 单帧时长（秒）
    
    # 遍历所有帧状态，合并连续相同状态的片段
    for i, speech in enumerate(is_speech[1:], 1):
        if speech != current_speech:
            # 计算当前片段时长，存入结果列表
            duration = i * frame_duration - start_time
            segments.append((start_time, duration, current_speech))
            # 更新下一片段的起始时间和状态
            start_time = i * frame_duration
            current_speech = speech
    
    # 添加最后一个片段（循环结束后未处理的最后一段）
    duration = len(is_speech) * frame_duration - start_time
    segments.append((start_time, duration, current_speech))
    
    return segments


def main():
    # -------------------------- 关键修改：替换为你的FLAC文件路径 --------------------------
    # 示例路径：Windows系统用 "D:/resources/test/1272/128104/128104_0001.flac"
    #          Linux/Mac系统用 "../resources/test/1272/128104/128104_0001.flac"
    flac_file = "../resources/test/1272/128104/128104_0001.flac"
    # -----------------------------------------------------------------------------------
    
    # 检查文件是否存在（避免FileNotFoundError）
    if not os.path.exists(flac_file):
        print(f"错误: 文件 {flac_file} 不存在，请检查路径是否正确！")
        return
    
    # 调用语音检测函数
    segments = detect_voice_segments(flac_file)
    
    # 格式化输出检测结果
    print("语音活动检测结果:")
    print("时间戳(秒) | 持续时间(秒) | 状态")
    print("-" * 40)
    for timestamp, duration, is_speech in segments:
        status = "说话" if is_speech else "停顿"
        # 保留2位小数，确保输出格式整齐
        print(f"{timestamp:.2f}      | {duration:.2f}        | {status}")


# 确保脚本被直接运行时才执行main()（避免被导入时自动执行）
if __name__ == "__main__":
    main()
