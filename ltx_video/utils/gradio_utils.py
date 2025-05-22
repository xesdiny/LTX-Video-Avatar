import logging
import threading
import shutil
from typing import Union
import datetime
import math
import os
from PIL import Image
import time
from logging.handlers import RotatingFileHandler
from ltx_video.utils.prompt_enhance_utils import beautiful_prompt_by_open_api, translate_prompt_to_zh, \
    understand_prompt_by_open_api


class CacheCleaner:
    def __init__(self, cache_dir: str, max_age_days: int = 7, check_interval: int = 3600):
        """
        初始化缓存清理器
        :param cache_dir: 缓存目录路径
        :param max_age_days: 文件最大保留天数
        :param check_interval: 检查间隔（秒）
        """
        self.cache_dir = os.path.expanduser(cache_dir)
        self.max_age_days = max_age_days
        self.check_interval = check_interval
        self.stop_flag = threading.Event()
        self.thread = None

    def clean_cache(self):
        """执行一次缓存清理"""
        try:
            now = time.time()
            files_removed = 0
            total_size_cleaned = 0

            for filename in os.listdir(self.cache_dir):
                file_path = os.path.join(self.cache_dir, filename)
                try:
                    # 获取文件的最后修改时间
                    file_mtime = os.path.getmtime(file_path)
                    file_size = os.path.getsize(file_path)

                    # 如果文件超过最大保留时间，则删除
                    if now - file_mtime > self.max_age_days * 86400:
                        shutil.rmtree(file_path)
                        print(f'remove {file_path}')
                        files_removed += 1
                        total_size_cleaned += file_size
                except (OSError, IOError) as e:
                    logging.error(f"Error processing file {file_path}: {str(e)}")

            if files_removed > 0:
                logging.info(f"Cache cleanup completed: removed {files_removed} files, "
                             f"freed {total_size_cleaned / (1024 * 1024):.2f} MB")

        except Exception as e:
            logging.error(f"Error during cache cleanup: {str(e)}")

    def cleanup_loop(self):
        """清理循环"""
        while not self.stop_flag.is_set():
            print(f"check cleanup_loop.....")
            self.clean_cache()
            # 等待下次检查，同时响应停止信号
            self.stop_flag.wait(self.check_interval)

    def start(self):
        """启动清理线程"""
        if self.thread is None:
            self.thread = threading.Thread(target=self.cleanup_loop, daemon=True)
            self.thread.start()
            logging.info(f"Cache cleaner started for {self.cache_dir}")

    def stop(self):
        """停止清理线程"""
        if self.thread is not None:
            self.stop_flag.set()
            self.thread.join()
            self.thread = None
            logging.info("Cache cleaner stopped")


# 添加全局状态跟踪
class QueueState:
    def __init__(self):
        self.total_tasks = 0
        self.running_tasks = 0
        self.pending_tasks = 0
        self.current_status = "Ready"
        self.latest_rtf = 0.0  # 添加 RTF 变量

    def update(self, running=None, pending=None, status=None, rtf=None):
        if running is not None:
            self.running_tasks = running
        if pending is not None:
            self.pending_tasks = pending
        if status is not None:
            self.current_status = status
        if rtf is not None:
            self.latest_rtf = round(rtf, 3)  # 保留3位小数
        self.total_tasks = self.running_tasks + self.pending_tasks

    def get_queue_html(self):
        return f"""
        <div class='status-container'>
            <p style='color: {("gray" if self.total_tasks == 0 else "blue")}; transition: color 0.3s ease;'>
                Queue Status: {("Idle" if self.total_tasks == 0 else f"{self.pending_tasks} pending, {self.running_tasks} running (total: {self.total_tasks})")}
            </p>
        </div>
        """

    def get_status_html(self):
        color = {
            "Ready": "green",
            "Processing": "orange",
            "Done": "green",
            "Error": "red",
            "In Queue": "blue"
        }.get(self.current_status, "gray")
        return f"""
        <div class='status-container'>
            <p style='color: {color}; transition: color 0.3s ease;'>
                Current Status: {self.current_status}
            </p>
        </div>
        """

    def get_rtf_html(self):
        color = "gray"
        if self.latest_rtf > 0:
            color = "green" if self.latest_rtf < 1 else "orange" if self.latest_rtf < 2 else "red"
        return f"""
        <div class='status-container'>
            <p style='color: {color}; transition: color 0.3s ease;'>
                Latest RTF: {(f"{self.latest_rtf:.3f}" if self.latest_rtf > 0 else "N/A")}
            </p>
        </div>
        """


def understand_prompt_by_open_api_fn(image_path: str,
                                     target_height: int,
                                     target_width: int,
                                     translate: bool = False):
    img_src_ = Image.open(image_path)
    w, h = img_src_.size
    if target_height != h or target_width != w:
        img_src_ = img_src_.resize((target_width, target_height), Image.LANCZOS)

    new_prompt = understand_prompt_by_open_api([img_src_],
                                               )[0]
    if translate:
        return new_prompt, translate_prompt_to_zh(new_prompt)
    else:
        return new_prompt, None


def beautiful_prompt_translate_fn(old_prompt: str):
    new_prompt = beautiful_prompt_by_open_api(old_prompt)[0]
    return new_prompt, translate_prompt_to_zh(new_prompt)


def change_ratio_fn(image: Union[str, Image.Image],
                    frame: int = 49,
                    num: int = 1, ):
    if image is None:
        return 512, 768
    return change_ratio(image, frame, num, 1536, 153, 32)


def change_ratio(image_input: Union[str, Image.Image],
                 sampler_frame: int = 49,
                 sampler_num: int = 1,
                 limit_image_size: int = 1024,
                 limit_number_frame: int = 153,
                 min_pixel: int = 32,
                 ):
    img_src_ = Image.open(image_input)
    w, h = img_src_.size
    time_scale = min(1.0, limit_number_frame / (sampler_frame * sampler_num))
    scale = min(1.0, math.sqrt(limit_image_size ** 2 / (w * h)) * time_scale)
    limit_width = round(w * scale / min_pixel) * min_pixel
    limit_height = round(h * scale / min_pixel) * min_pixel
    return limit_height, limit_width


def setup_logger(log_dir):
    """
    设置日志配置
    """
    if not os.path.exists(log_dir):
        os.makedirs(log_dir, exist_ok=True)

    # 生成带时间戳的日志文件名
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = os.path.join(log_dir, f'ltx_video_{timestamp}.log')

    # 创建logger
    custom_logger = logging.getLogger('LTXVideo')
    custom_logger.setLevel(logging.INFO)

    # 清除已有的处理器
    custom_logger.handlers = []

    # 创建文件处理器
    file_handler = RotatingFileHandler(
        log_file,
        maxBytes=10 * 1024 * 1024,  # 10MB
        backupCount=5
    )
    file_handler.setLevel(logging.INFO)

    # 创建控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)

    # 创建格式器
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler.setFormatter(formatter)
    console_handler.setFormatter(formatter)

    # 添加处理器到logger
    custom_logger.addHandler(file_handler)
    custom_logger.addHandler(console_handler)

    return custom_logger


def read_recent_logs(log_dir, lines=1000):
    """
    读取最新的日志内容

    Args:
        log_dir: 日志目录
        lines: 要读取的行数

    Returns:
        str: 最新的日志内容
    """
    try:
        # 获取最新的日志文件
        log_files = [f for f in os.listdir(log_dir) if f.startswith('ltx_video_') and f.endswith('.log')]
        if not log_files:
            return "No log files found."

        latest_log = max(log_files, key=lambda x: os.path.getctime(os.path.join(log_dir, x)))
        log_path = os.path.join(log_dir, latest_log)

        # 读取最后N行
        with open(log_path, 'r') as f:
            # 使用列表存储所有行
            all_lines = f.readlines()
            # 获取最后1000行
            recent_lines = all_lines[-lines:] if len(all_lines) > lines else all_lines
            return ''.join(recent_lines)
    except Exception as e:
        return f"Error reading logs: {str(e)}"
