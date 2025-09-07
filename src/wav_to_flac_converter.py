import os
import subprocess
import argparse

def convert_wav_to_flac(input_dir, output_dir, overwrite=False):
    """
    批量将WAV文件转换为FLAC格式
    :param input_dir: 输入目录，包含WAV文件
    :param output_dir: 输出目录，保存FLAC文件
    :param overwrite: 是否覆盖已存在的文件
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 遍历输入目录中的所有文件
    for root, dirs, files in os.walk(input_dir):
        # 为输出目录创建对应的子目录结构
        relative_path = os.path.relpath(root, input_dir)
        output_subdir = os.path.join(output_dir, relative_path)
        os.makedirs(output_subdir, exist_ok=True)
        
        # 处理每个WAV文件
        for file in files:
            if file.lower().endswith('.wav'):
                input_path = os.path.join(root, file)
                output_filename = os.path.splitext(file)[0] + '.flac'
                output_path = os.path.join(output_subdir, output_filename)
                
                # 检查文件是否已存在
                if os.path.exists(output_path) and not overwrite:
                    print(f"文件已存在，跳过: {output_path}")
                    continue
                
                # 使用ffmpeg进行转换
                try:
                    # 执行ffmpeg命令，静音输出
                    subprocess.run(
                        ['ffmpeg', '-hide_banner', '-loglevel', 'error', '-i', input_path, output_path],
                        check=True
                    )
                    print(f"转换成功: {input_path} -> {output_path}")
                except subprocess.CalledProcessError as e:
                    print(f"转换失败 {input_path}: {e}")

if __name__ == "__main__":
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='批量将WAV文件转换为FLAC格式')
    parser.add_argument('input_dir', help='/home/xiaolin/IdeaProjects/ai-human-voice-teller/resources/test/288045')
    parser.add_argument('output_dir', help='/home/xiaolin/IdeaProjects/ai-human-voice-teller/resources/test/288045/50')
    parser.add_argument('-o', '--overwrite', action='store_true', help='覆盖已存在的文件')
    
    args = parser.parse_args()
    
    # 执行转换
    convert_wav_to_flac(args.input_dir, args.output_dir, args.overwrite)
