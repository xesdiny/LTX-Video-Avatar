import logging
import traceback
import threading
import shutil
import json
import datetime
import argparse
import os
from typing import List

import ast
import torch
import gradio as gr
from pathlib import Path
import torch.distributed as dist
import time
from omegaconf import OmegaConf
from xfuser.core.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
)

from diffusers.utils import logging as diffusers_loggin

from arguments import add_sampling_config_args, add_common_config_args
from inference import create_ltx_video_pipeline, create_ltx_video_lora
from inference_parallel import parallelize_ltx, infer
from ltx_video.utils.gradio_utils import read_recent_logs, setup_logger, beautiful_prompt_translate_fn, \
    understand_prompt_by_open_api_fn, change_ratio_fn, QueueState, CacheCleaner
from ltx_video.utils.prompt_enhance_utils import translate_prompt, \
    beautiful_prompt_by_open_api, translate_prompt_to_zh

logger = diffusers_loggin.get_logger("LTX-Video")
# 示例日志
logger.info("Starting Gradio service...")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
REQUESTS_FILE_PREFIX = 'ltx_request_'


def parse_args():
    parser = argparse.ArgumentParser(description="Inference Gradio for LTX")
    parser.add_argument("--pipeline_config", type=str, default="config/gradio_config.yaml")
    parser.add_argument("--output_dir", type=str, default="outputs")
    parser.add_argument("--log_dir", type=str, default="outputs/log")
    parser.add_argument("--port", type=int, default=11238)
    return parser.parse_args()


class LTXGenerator:
    config_file = os.path.join(BASE_DIR, 'config/gradio_config.yaml')

    def __init__(self, config_file: str = None,
                 output_folder: str = 'outputs'):
        config_file = config_file if config_file is not None else self.config_file
        print(f'{config_file=}')
        config = OmegaConf.load(config_file)

        dist.init_process_group("nccl")
        init_distributed_environment(
            rank=dist.get_rank(),
            world_size=dist.get_world_size()
        )
        assert (dist.get_world_size() == 4 or dist.get_world_size() == 3 or dist.get_world_size() == 1)
        initialize_model_parallel(
            sequence_parallel_degree=1,
            ulysses_degree=1,
            classifier_free_guidance_degree=dist.get_world_size(),
        )
        self.local_rank = dist.get_rank()
        self.output_dir = output_folder
        if self.local_rank == 0:
            os.makedirs(self.output_dir, exist_ok=True)
        # env openai
        os.environ.setdefault("OPENAI_UNDERSTAND_URL", config.prompt_enhancer_image_caption_model_openapi_url)
        os.environ.setdefault("OPENAI_UNDERSTAND_API_KEY", config.prompt_enhancer_image_caption_model_openapi_key)
        # init Ltx
        self.ckpt_version = config.get('version', os.path.basename(config.checkpoint_path))
        self.lora_version = config.get('lora_version', config.get("lora_model_name_or_path_or_dict", None))

        self.pipe = create_ltx_video_pipeline(
            ckpt_path=config.checkpoint_path,
            precision=config.precision,
            text_encoder_model_name_or_path=config.text_encoder_model_name_or_path,
            sampler=config.sampler if 'sampler' in config else None,
            device='cuda:{}'.format(self.local_rank) if self.local_rank > -1 else 'cpu',
            offload_to_cpu=config.offload_to_cpu,
            enhance_prompt=False,
            prompt_enhancer_api=config.prompt_enhancer_api,
            wav2vec_model_path=config.wav2vec_model_path,
            audio_proj_path=config.audio_proj_path,
            vocal_separator_model=config.get('vocal_separator_model', None),
            wav2vec_feature_mode=config.get('wav2vec_feature_mode', 'all_hidden_status'),
            window_range=ast.literal_eval(config["window_range"]) if 'window_range' in config else (-2, 3),
            transformer_type=config.transformer_type,
        )
        create_ltx_video_lora(
            self.pipe,
            lora_model_name_or_path_or_dict=config.get("lora_model_name_or_path_or_dict", None),
            lora_adapter_name=config.get('lora_adapter_name', "test"),
            fuse_lora=config.get('fuse_lora', False),
            lora_scale=config.get('lora_scale', 0.7)
        )
        parallelize_ltx(self.pipe)
        self.device = self.pipe._execution_device
        # Warmup
        self.warmup()

    def warmup(self):
        """执行一次推理预热"""
        if self.local_rank == 0:
            logger.info("Warming up...")
        dummy_image = "assets/examples/20250313-202115-1.jpg"
        dummy_txt = "assets/examples/20250313-202115-1.txt"
        dummy_wav = "assets/examples/candy.wav"

        with open(dummy_txt, "r", encoding="utf-8") as f:
            lines = f.read()
            self.generate_video(dummy_image,
                                prompt=lines,
                                negative_prompt="worst quality, inconsistent motion, blurry, jittery, distorted",
                                wav_path=dummy_wav,
                                num_inference_steps=1)
        if self.local_rank == 0:
            logger.info("Warm up completed")

    def generate_video(self, image_path: str,
                       prompt: str,
                       negative_prompt: str,
                       wav_path: str,
                       generate_num: int = 1,
                       seed: int = 42,
                       num_frames: int = 49,
                       text_guidance_scale: float = 4.5,
                       audio_guidance_scale_start: float = 1.0,
                       audio_guidance_scale_end: float = 5.0,
                       audio_start_percent: float = 0.1,
                       audio_end_percent: float = 0.9,
                       fps: int = 25,
                       target_width: int = 768,
                       target_height: int = 512,
                       num_inference_steps: int = 40):
        """生成视频的主要函数"""
        try:
            # 1. 构建输入参数,传参调整
            generate_parse = argparse.ArgumentParser(description="Ltx")
            generate_parse = add_sampling_config_args(generate_parse)
            generate_parse = add_common_config_args(generate_parse)
            generate_args, args_list = generate_parse.parse_known_args(args=['--pipeline_config', self.config_file])
            if isinstance(generate_args.skip_block_list, int):
                generate_args.skip_block_list = [int(generate_args.skip_block_list)]
            elif isinstance(generate_args.skip_block_list, List):
                generate_args.skip_block_list = [int(i) for i in generate_args.skip_block_list]
            generate_args.offload_to_cpu = True
            generate_args.prompt = prompt
            generate_args.negative_prompt = negative_prompt
            generate_args.wav_path = wav_path
            if generate_num > 1:
                generate_args.seed = [seed + i for i in range(generate_num)]
            else:
                generate_args.seed = seed
            generate_args.guidance_scale = text_guidance_scale
            generate_args.audio_guidance_scale_start = audio_guidance_scale_start
            generate_args.audio_guidance_scale_end = audio_guidance_scale_end
            generate_args.audio_start_percent = audio_start_percent
            generate_args.audio_end_percent = audio_end_percent
            generate_args.num_frames = num_frames
            generate_args.frame_rate = fps
            generate_args.width = target_width
            generate_args.height = target_height
            generate_args.num_inference_steps = num_inference_steps
            generate_args.conditioning_media_paths = [image_path]
            generate_args.conditioning_start_frames = [0]
            generate_args.conditioning_strengths = [1.0]
            generate_args.output_path = (
                Path(self.output_dir)
                if self.output_dir
                else Path(f"outputs/{datetime.datetime.today().strftime('%Y-%m-%d')}")
            )

            # 2. 执行生成流程
            output_filename_list = infer(factory=self.pipe, args=generate_args, rank=self.local_rank)

            return output_filename_list

        except Exception as e:
            traceback.print_exc()
            logger.error(f"Error in process: {str(e)}")
            return 'Server error'


def process_inputs(image_path: str,
                   prompt: str,
                   negative_prompt: str,
                   wav_path: str = None,
                   generate_num: int = 1,
                   seed: int = 42,
                   num_frames: int = 49,
                   text_guidance_scale: float = 4.5,
                   audio_guidance_scale_start: float = 1.0,
                   audio_guidance_scale_end: float = 5.0,
                   audio_start_percent: float = 0.1,
                   audio_end_percent: float = 0.9,
                   fps: int = 25,
                   target_width: int = 768,
                   target_height: int = 512, ):
    try:
        if generator.local_rank == 0:
            if image_path is not None and prompt is not None:
                request_id = int(time.time() * 1000)
                flag_file = os.path.join(generator.output_dir, f"{REQUESTS_FILE_PREFIX}{request_id}")

                # 将数据写入 JSON 文件
                data = {
                    "image_path": str(image_path),
                    "prompt": prompt,
                    "negative_prompt": negative_prompt,
                    "wav_path": wav_path,
                    "generate_num": generate_num,
                    "seed": seed,
                    "num_frames": num_frames,
                    "text_guidance_scale": text_guidance_scale,
                    "audio_guidance_scale_start": audio_guidance_scale_start,
                    "audio_guidance_scale_end": audio_guidance_scale_end,
                    "audio_start_percent": audio_start_percent,
                    "audio_end_percent": audio_end_percent,
                    "fps": fps,
                    "target_width": target_width,
                    "target_height": target_height,
                }

                with open(flag_file, "w", encoding="utf-8") as f:
                    json.dump(data, f, ensure_ascii=False, indent=4)
                logger.info(f"processing request: {data}")

                # 传入新参数
                output = generator.generate_video(
                    **data,
                )

                # 处理完成后删除标记文件
                if os.path.exists(flag_file):
                    os.remove(flag_file)

                # 设置完成标志
                completion_tensor = torch.ones(1, device=generator.device)
                dist.broadcast(completion_tensor, src=0)
                # 等待所有进程完成
                dist.barrier()

                return output
            raise ValueError(
                f"image:{image_path} is None"
            )
        else:
            # 从进程：检查所有请求文件
            request_files = [f for f in os.listdir(generator.output_dir) if f.startswith(REQUESTS_FILE_PREFIX)]
            if request_files:
                try:
                    # 只处理最新的请求Json文件
                    flag_file = sorted(request_files)[-1]
                    full_path = os.path.join(generator.output_dir, flag_file)
                    with open(full_path, "r", encoding="utf-8") as f:
                        data = json.load(f)
                        print(f"Process {generator.local_rank} processing request: {data}")
                        generator.generate_video(**data)

                        # 等待主进程的完成信号
                        completion_tensor = torch.zeros(1, device=generator.device)
                        dist.broadcast(completion_tensor, src=0)
                        if completion_tensor.item() == 1:
                            print(f"Process {generator.local_rank} completed request")
                        # 等待所有进程完成
                        dist.barrier()

                except Exception as e:
                    print(f"Error reading request file {flag_file}: {str(e)}")
                    traceback.print_exc()
            return None

    except Exception as e:
        traceback.print_exc()
        logger.error(f"Error in process {generator.local_rank}: {str(e)}")
        try:
            # 确保错误情况下也能同步
            dist.barrier()
        except:
            pass
        return None


def create_gradio_server(args):
    generator = LTXGenerator(config_file=args.pipeline_config,
                             output_folder=args.output_dir)

    queue_state = QueueState()

    cache_dir = os.path.join(args.output_dir, "gradio_cache")
    if generator.local_rank == 0:
        os.makedirs(cache_dir, exist_ok=True)
        # 创建并启动缓存清理器
        cache_cleaner = CacheCleaner(
            cache_dir=cache_dir,
            max_age_days=3,
            check_interval=3600  # 每小时检查一次
        )
        cache_cleaner.start()

    os.environ["GRADIO_TEMP_DIR"] = cache_dir

    with gr.Blocks() as demo:
        gr.Markdown("# LTX-Video Generation")
        gr.Markdown("Upload an image with any aspect ratio smaller than 1K to generate a video.")
        gr.Markdown(f"ckpt version: {generator.ckpt_version}")
        gr.Markdown(f"Lora version: {generator.lora_version}")

        with gr.Row():
            with gr.Column():
                image_input = gr.Image(type="filepath", label="Input Image")
                audio_input = gr.Audio(type="filepath", label="Input Audio")
                generate_num = gr.Slider(label="Generate Number",
                                         value=1,
                                         minimum=1,
                                         maximum=4,
                                         step=1)
                # 添加新的控制参数(可选展示)
                with gr.Accordion("Choice Set", open=False):
                    prompt_input = gr.Textbox(
                        label="Prompt",
                        value="",
                        info=""
                    )
                    negative_prompt = gr.Textbox(
                        label="Negative Prompt",
                        value=
                        "low quality, worst quality, deformed, distorted, disfigured, motion smear, motion artifacts, fused fingers, bad anatomy, weird hand, ugl"
                    )
                    with gr.Row():
                        zh_prompt = gr.Textbox(label="中文Prompt", value="")
                    with gr.Row():
                        trans_btn = gr.Button("中译英")
                        understand_btn = gr.Button("理解图片")
                        beautiful_prompt_btn = gr.Button("美化提示")

                    num_frames = gr.Slider(label="Video Length",
                                           value=97,
                                           minimum=9,
                                           maximum=153,
                                           step=8)

                    fps_slider = gr.Slider(label="FPS",
                                           value=25,
                                           minimum=16,
                                           maximum=30,
                                           step=1)
                    width_slider = gr.Slider(label="Video Width",
                                             value=720,
                                             minimum=128,
                                             maximum=1440,
                                             step=32)
                    height_slider = gr.Slider(label="Video Height",
                                              value=480,
                                              minimum=128,
                                              maximum=1440,
                                              step=32)
                    seed = gr.Number(
                        label="Random Seed",
                        value=None,
                        precision=0,
                        info="Set random seed (optional)"
                    )
                    with gr.Row():
                        text_guidance_scale = gr.Slider(label="Text CFG",
                                                        value=4.5,
                                                        minimum=1,
                                                        maximum=10,
                                                        step=0.1)
                    with gr.Row():
                        audio_guidance_scale_start = gr.Slider(label="Audio CFG scale to use for the start steps",
                                                               value=1.0,
                                                               minimum=1,
                                                               maximum=10,
                                                               step=0.1)
                        audio_guidance_scale_end = gr.Slider(label="Audio CFG scale to use for the End steps",
                                                             value=5.0,
                                                             minimum=1,
                                                             maximum=10,
                                                             step=0.1)
                    with gr.Row():
                        audio_start_percent = gr.Slider(label="Start percent of the steps to apply cfg",
                                                        value=0.1,
                                                        minimum=0.0,
                                                        maximum=1.0,
                                                        step=0.01)
                        audio_end_percent = gr.Slider(label="End percent of the steps to apply cfg",
                                                      value=0.9,
                                                      minimum=0.0,
                                                      maximum=1.0,
                                                      step=0.01)
                with gr.Row():
                    submit_btn = gr.Button("Generate Video")
                    view_log_btn = gr.Button("查看日志")

            with gr.Column():
                video_output = gr.Gallery(
                    label="Generated Videos",
                    show_label=True,
                    elem_id="gallery",
                    columns=[2],
                    rows=[2],
                    show_download_button=True,
                    show_fullscreen_button=True
                )
                # 使用 Textbox 替代 Modal
                log_content = gr.Textbox(
                    label="最近日志",
                    lines=30,
                    max_lines=30,
                    interactive=False,
                    show_copy_button=True,
                    visible=False  # 初始时隐藏
                )

        with gr.Row():
            # 添加一个隐藏日志的按钮
            hide_log_btn = gr.Button("关闭日志", visible=False)

        # 添加队列状态显示，包括 RTF
        with gr.Row():
            queue_status = gr.HTML(
                value=queue_state.get_queue_html(),
                elem_id="queue_status",  # 添加唯一ID
            )
            running_status = gr.HTML(
                value=queue_state.get_status_html(),
                elem_id="running_status",  # 添加唯一ID
            )
            rtf_status = gr.HTML(
                value=queue_state.get_rtf_html(),
                elem_id="rtf_status",  # 添加唯一ID
            )
        # 使用修改后的 JavaScript 实现定期更新
        demo.load(
            fn=None,
            inputs=None,
            outputs=None,
            js="""
            function() {
                const style = document.createElement('style');
                style.textContent = `
                    .status-container {
                        transition: opacity 0.3s ease;
                    }
                    .status-container.updating {
                        opacity: 0.8;
                    }
                `;
                document.head.appendChild(style);

                let updateInterval;
                function startUpdates() {
                    if (!updateInterval) {
                        updateInterval = setInterval(() => {
                            const updateButton = document.getElementById('status_update_trigger');
                            if (updateButton) {
                                updateButton.click();
                            }
                        }, 1000);
                    }
                }

                function stopUpdates() {
                    if (updateInterval) {
                        clearInterval(updateInterval);
                        updateInterval = null;
                    }
                }

                if (document.readyState === 'complete') {
                    startUpdates();
                } else {
                    window.addEventListener('load', startUpdates);
                }

                document.addEventListener('visibilitychange', () => {
                    if (document.hidden) {
                        stopUpdates();
                    } else {
                        startUpdates();
                    }
                });

                return () => {
                    stopUpdates();
                    window.removeEventListener('load', startUpdates);
                };
            }
            """
        )

        # 添加状态更新触发器，设置特定的 elem_id
        status_update_trigger = gr.Button("Update Status", visible=False, elem_id="status_update_trigger")

        def update_status():
            """更新状态显示"""
            if generator.local_rank == 0:
                try:
                    if hasattr(demo, "_queue"):
                        pending = demo._queue.get_status().queue_size
                        running = queue_state.running_tasks

                        queue_state.update(
                            running=running,
                            pending=pending,
                            status="Processing" if running > 0 else "Ready" if pending == 0 else "In Queue"
                        )
                        # print(f"Queue status - Pending: {pending}, Running: {running}, RTF: {queue_state.latest_rtf}")
                    else:
                        queue_state.update(running=0, pending=0, status="Ready")

                except Exception as e:
                    print(f"Error updating status: {e}")
                    queue_state.update(running=0, pending=0, status="Unknown")

                return queue_state.get_queue_html(), queue_state.get_status_html(), queue_state.get_rtf_html()
            return "", "", ""

        # 修改状态更新绑定，添加 RTF 显示
        status_update_trigger.click(
            fn=update_status,
            inputs=None,
            outputs=[queue_status, running_status, rtf_status],
            show_progress="hidden"
        )

        def process_with_status(image_path: str,
                                prompt: str,
                                negative_prompt: str,
                                wav_path: str,
                                generate_num: int = 1,
                                seed: int = 42,
                                num_frames: int = 49,
                                text_guidance_scale: float = 4.5,
                                audio_guidance_scale_start: float = 1.0,
                                audio_guidance_scale_end: float = 5.0,
                                audio_start_percent: float = 0.1,
                                audio_end_percent: float = 0.9,
                                fps: int = 25,
                                target_width: int = 768,
                                target_height: int = 512, ):
            """处理请求并更新状态"""
            try:
                if generator.local_rank == 0:
                    queue_state.update(running=queue_state.running_tasks + 1)
                    duration = num_frames / fps
                    start_time = time.time()

                    # 判定参数合法性

                    # prompt 判断是否自动获取&增强
                    generate_prompt = len(prompt.split()) < 5
                    enhance_prompt = len(prompt.split()) < 50
                    if generate_prompt:
                        new_prompt, _ = understand_prompt_by_open_api_fn(image_path, target_height=target_height,
                                                                         target_width=target_width)
                    elif generate_prompt is False and enhance_prompt:
                        new_prompt = beautiful_prompt_by_open_api(prompt)[0]
                    else:
                        new_prompt = prompt
                    zh_prompt = translate_prompt_to_zh(new_prompt)

                    # 传入新参数
                    result = process_inputs(
                        image_path=image_path,
                        prompt=new_prompt,
                        negative_prompt=negative_prompt,
                        wav_path=wav_path,
                        generate_num=generate_num,
                        seed=seed,
                        num_frames=num_frames,
                        text_guidance_scale=text_guidance_scale,
                        audio_guidance_scale_start=audio_guidance_scale_start,
                        audio_guidance_scale_end=audio_guidance_scale_end,
                        audio_start_percent=audio_start_percent,
                        audio_end_percent=audio_end_percent,
                        fps=fps,
                        target_width=target_width,
                        target_height=target_height
                    )

                    # 计算处理时间和 RTF
                    process_time = time.time() - start_time
                    rtf = process_time / duration
                    queue_state.update(rtf=rtf)

                    logger.info(
                        f"Process completed - Duration: {duration:.2f}s, Process time: {process_time:.2f}s, RTF: {rtf:.3f} save on {result}"
                    )

                    return result, new_prompt, zh_prompt
                return None
            except Exception as e:
                traceback.print_exc()
                return None
            finally:
                if generator.local_rank == 0:
                    queue_state.update(running=queue_state.running_tasks - 1)

        # 根据传入图片获取基本信息做修正
        image_input.change(fn=change_ratio_fn,
                           inputs=[image_input, num_frames, generate_num],
                           outputs=[height_slider, width_slider])

        # 添加清空 prompt 和 zh_prompt 的功能
        def clear_prompts(image_path):
            if image_path is not None:
                return "", ""
            return None, None

        image_input.change(fn=clear_prompts,
                           inputs=[image_input],
                           outputs=[prompt_input, zh_prompt])

        # 提示词翻译
        trans_btn.click(translate_prompt, [zh_prompt], [prompt_input])

        # 图片理解
        translate_label = gr.Checkbox(value=True, visible=False)
        understand_btn.click(
            understand_prompt_by_open_api_fn,
            [image_input, height_slider, width_slider, translate_label],
            [prompt_input, zh_prompt]
        )

        # 提示词增强&翻译中文
        beautiful_prompt_btn.click(
            beautiful_prompt_translate_fn,
            [prompt_input],
            [prompt_input, zh_prompt]
        )

        # 绑定提交按钮，只输出视频结果
        submit_btn.click(
            fn=process_with_status,
            inputs=[
                image_input, prompt_input, negative_prompt, audio_input, generate_num, seed,
                num_frames, text_guidance_scale,
                audio_guidance_scale_start, audio_guidance_scale_end, audio_start_percent, audio_end_percent,
                fps_slider, width_slider, height_slider
            ],
            outputs=[video_output, prompt_input, zh_prompt],
            api_name="generate"
        )

        # 查看日志按钮点击事件
        def show_logs():
            logs = read_recent_logs(args.log_dir)
            return gr.update(value=logs, visible=True)

        view_log_btn.click(
            show_logs,
            outputs=log_content
        )

        def hide_logs():
            return [
                gr.update(visible=False),  # 隐藏日志内容
                gr.update(visible=False)  # 隐藏关闭按钮
            ]

        # 显示日志时也显示关闭按钮
        def show_logs_with_button():
            logs = read_recent_logs(args.log_dir)
            return [
                gr.update(value=logs, visible=True),  # 显示日志内容
                gr.update(visible=True)  # 显示关闭按钮
            ]

        view_log_btn.click(
            show_logs_with_button,
            outputs=[log_content, hide_log_btn]
        )

        hide_log_btn.click(
            hide_logs,
            outputs=[log_content, hide_log_btn]
        )

        # 添加自动刷新间隔设置
        demo.config.update({
            "reload_interval": 1,  # 1秒刷新一次
            "enable_queue": True,
            "show_progress": True,
        })

    return demo, generator, cache_cleaner if generator.local_rank == 0 else None


if __name__ == "__main__":
    os.environ["NCCL_TIMEOUT"] = "30"

    args = parse_args()
    port = args.port
    logger = setup_logger(args.log_dir)

    demo, generator, cache_cleaner = create_gradio_server(args)

    # 清理所有旧的请求文件
    for f in os.listdir(generator.output_dir):
        if f.startswith(REQUESTS_FILE_PREFIX):
            try:
                os.remove(os.path.join(generator.output_dir, f))
            except:
                pass
    if generator.local_rank == 0:
        try:
            demo.queue(
                max_size=5,
                status_update_rate=1,
            )
            demo.launch(
                server_name="0.0.0.0",
                server_port=port,
                share=True,
                show_error=True,
            )
        finally:
            # 确保在程序退出时停止缓存清理
            if cache_cleaner:
                cache_cleaner.stop()
    else:
        print(f"Process {generator.local_rank} started")
        while True:
            try:
                process_inputs(None, None, None, None)
                time.sleep(1)
            except Exception as e:
                print(f"Error in process {generator.local_rank}: {str(e)}")
                break
