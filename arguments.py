import argparse
from typing import Optional, List
from pathlib import Path

import ast
import yaml

def add_model_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """添加模型配置相关的参数"""
    # Directories
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        default="ltxv-2b-0.9.6-dev-04-25.safetensors",
        help="Path to a safetensors file that contains all model parts.",
    )
    parser.add_argument(
        "--transformer_path",
        type=str,
        default="konakona/ltxvideo_q8"
    )
    parser.add_argument(
        "--text_encoder_model_name_or_path",
        type=str,
        default="PixArt-alpha/PixArt-XL-2-1024-MS",
        help="Local path or model identifier for both the tokenizer and text encoder. Defaults to pretrained model on Hugging Face.",
    )

    parser.add_argument(
        "--spatial_upscaler_model_path",
        type=str,
        default=None,
        help="ltxv-spatial-upscaler-0.9.7.safetensors",
    )

    parser.add_argument(
        "--wav2vec_model_path",
        type=str,
        default="facebook/wav2vec2-base-960h",
        help="Local path or model identifier for the audio feature. Defaults to pretrained model on Hugging Face.",
    )

    parser.add_argument(
        "--audio_proj_path",
        type=str,
        default=None,
        help="Local path or model identifier for wav2vec. Defaults to pretrained model  memoavatar/memo  in `audio_proj` file on Hugging Face.",
    )
    parser.add_argument(
        "--vocal_separator_model",
        type=str,
        default=None,
        help="",
    )
    parser.add_argument(
        "--wav2vec_feature_mode",
        type=str,
        default="all_hidden_status",
        help="",
    )
    parser.add_argument(
        "--window_range",
        type=tuple,
        default=(-2, 3),
        help="",
    )

    # Prompt enhancement
    parser.add_argument(
        "--prompt_enhancer_image_caption_model_name_or_path",
        type=str,
        default="MiaoshouAI/Florence-2-large-PromptGen-v2.0",
        help="Path to the image caption model",
    )
    parser.add_argument(
        "--prompt_enhancer_llm_model_name_or_path",
        type=str,
        default="unsloth/Llama-3.2-3B-Instruct",
        help="Path to the LLM model, default is Llama-3.2-3B-Instruct, but you can use other models like Llama-3.1-8B-Instruct, or other models supported by Hugging Face",
    )

    parser.add_argument(
        "--disable_lora_adapter",
        action="store_true",
        help="",
    )

    parser.add_argument(
        "--lora_model_name_or_path_or_dict",
        type=str,
        default=None,
        help="",
    )
    parser.add_argument(
        "--lora_adapter_name",
        type=str,
        default="test",
        help="",
    )
    parser.add_argument(
        "--fuse_lora",
        action="store_true",
        help="",
    )
    parser.add_argument(
        "--lora_scale",
        type=float,
        default=0.7,
        help="Guidance scale.",
    )

    return parser

def add_sampling_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """添加采样和生成相关的参数"""
    # Pipeline parameters
    parser.add_argument(
        "--input_image_path", type=str, help="Path to the input image file"
    )
    # video-to-video arguments:
    parser.add_argument(
        "--input_media_path",
        type=str,
        default=None,
        help="Path to the input video (or image) to be modified using the video-to-video pipeline",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Path to the folder to save output video, if None will save in outputs/ directory.",
    )
    parser.add_argument("--seed", type=int, nargs="*", default="171198")
    parser.add_argument(
        "--num_inference_steps", type=int, default=40, help="Number of inference steps"
    )
    parser.add_argument(
        "--num_images_per_prompt",
        type=int,
        default=1,
        help="Number of images per prompt",
    )
    parser.add_argument(
        "--guidance_scale",
        type=float,
        default=3,
        help="Guidance scale.",
    )
    parser.add_argument(
        "--audio_guidance_scale_start",
        type=float,
        default=1.0,
        help="Start step Audio feature guidance scale.",
    )
    parser.add_argument(
        "--audio_guidance_scale_end",
        type=float,
        default=5,
        help="End step Audio feature guidance scale.",
    )
    parser.add_argument(
        "--audio_start_percent",
        type=float,
        default=0.1,
        help="0~1, Start percent of the steps to apply Audio cfg.",
    )
    parser.add_argument(
        "--audio_end_percent",
        type=float,
        default=0.9,
        help="0~1,End percent of the steps to apply Audio cfg.",
    )
    parser.add_argument(
        "--stg_scale",
        type=float,
        default=1,
        help="Spatiotemporal guidance scale. 0 to disable STG.",
    )
    parser.add_argument(
        "--rescaling_scale",
        type=float,
        default=0.7,
        help="Spatiotemporal guidance rescaling scale. 1 to disable rescale.",
    )
    parser.add_argument(
        "--stg_mode",
        type=str,
        default="attention_values",
        help="Spatiotemporal guidance mode. It can be one of 'attention_values' (default), 'attension_skip', 'residual', or 'transformer_block'.",
    )
    parser.add_argument(
        "--skip_block_list",
        nargs="*",
        default=19,
        type=int,
        help="Layers to block for spatiotemporal guidance. Comma separated list of integers.",
    )
    parser.add_argument(
        "--image_cond_noise_scale",
        type=float,
        default=0.15,
        help="Amount of noise to add to the conditioned image",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=480,
        help="Height of the output video frames. Optional if an input image provided.",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=704,
        help="Width of the output video frames. If None will infer from input image.",
    )
    parser.add_argument(
        "--num_frames",
        type=int,
        default=121,
        help="Number of frames to generate in the output video",
    )
    parser.add_argument(
        "--frame_rate", type=int, default=25, help="Frame rate for the output video"
    )

    # VAE noise augmentation
    parser.add_argument(
        "--decode_timestep",
        type=float,
        default=0.05,
        help="Timestep for decoding noise",
    )
    parser.add_argument(
        "--decode_noise_scale",
        type=float,
        default=0.025,
        help="Noise level for decoding noise",
    )

    # Prompts
    parser.add_argument(
        "--prompt",
        type=str,
        nargs="*",
        help="Text prompt to guide generation",
    )
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default="low quality, worst quality, deformed, distorted, disfigured, motion smear, motion artifacts, fused fingers, bad anatomy, weird hand, ugl",
        help="Negative prompt for undesired features",
    )

    # Prompts enhance
    parser.add_argument(
        "--prompt_enhancement_words_threshold",
        type=int,
        default=50,
        help="Enable prompt enhancement only if input prompt has fewer words than this threshold. Set to 0 to disable enhancement completely.",
    )
    parser.add_argument(
        "--prompt_enhancer_image_caption_model_openapi_url",
        type=str,
        default="http://localhost:8001/v1",
        help="",
    )
    parser.add_argument(
        "--prompt_enhancer_image_caption_model_openapi_key",
        type=str,
        default="token-abc456",
        help="",
    )

    # Conditioning arguments
    parser.add_argument(
        "--conditioning_media_paths",
        type=str,
        nargs="*",
        help="List of paths to conditioning media (images or videos). Each path will be used as a conditioning item.",
    )
    parser.add_argument(
        "--conditioning_strengths",
        type=float,
        nargs="*",
        help="List of conditioning strengths (between 0 and 1) for each conditioning item. Must match the number of conditioning items.",
    )
    parser.add_argument(
        "--conditioning_start_frames",
        type=int,
        nargs="*",
        help="List of frame indices where each conditioning item should be applied. Must match the number of conditioning items.",
    )
    parser.add_argument(
        "--sampler",
        type=str,
        choices=["uniform", "linear-quadratic", "from_checkpoint"],
        default="from_checkpoint",
        help="Sampler to use for noise scheduling. Can be either 'uniform' or 'linear-quadratic'. If not specified, uses the sampler from the checkpoint.",
    )
    parser.add_argument(
        "--stochastic_sampling",
        action="store_true",
        help="Runs inference with stochastic sampling.",
    )

    # audio arguments
    parser.add_argument(
        "--wav_path",
        type=str,
        nargs="*",
        help="Wav file to align lip.",
    )
    return parser


def add_common_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument(
        "--pipeline_config",
        type=str,
        required=True,
        default="configs/ltxv-2b-0.9.6-dev-audio.yaml",
        help="The path to the config file for the pipeline, which contains the parameters for the pipeline",
    )
    parser.add_argument(
        "--pipeline_type",
        default="base",
        choices=["base", "multi-scale"],
    )
    parser.add_argument(
        "--transformer_type",
        default="diffusers",
        choices=["q8_kernels", "diffusers"]
    )

    parser.add_argument(
        "--device",
        default=None,
        help="Device to run inference on. If not specified, will automatically detect and use CUDA or MPS if available, else CPU.",
    )
    parser.add_argument(
        "--precision",
        choices=["bfloat16", "mixed_precision"],
        default="bfloat16",
        help="Sets the precision for the transformer and tokenizer. Default is bfloat16. If 'mixed_precision' is enabled, it moves to mixed-precision.",
    )
    parser.add_argument(
        "--offload_to_cpu",
        action="store_true",
        help="Offloading unnecessary computations to CPU.",
    )

    parser.add_argument(
        "--prompt_enhancer_api",
        action="store_true",
        help="Enable prompt enhancement use api server",
    )
    return parser

def get_args(args_list=None, parser=None):
    """解析所有参数"""
    if parser is None:
        parser = argparse.ArgumentParser(description="Ltx")
    else:
        assert isinstance(parser, argparse.ArgumentParser)
    parser = add_common_config_args(parser)
    parser = add_model_config_args(parser)
    parser = add_sampling_config_args(parser)
    args = parser.parse_args(args_list)

    # 读取pipeline_config文件
    if not Path(args.pipeline_config).is_file():
        raise ValueError(f"Pipeline config file {args.pipeline_config} does not exist")

    with open(args.pipeline_config, "r") as f:
        pipeline_config = yaml.safe_load(f)

    # 1. 模型路径相关参数：pipeline_config优先
    if "pipeline_type" in pipeline_config:
        args.pipeline_type = pipeline_config["pipeline_type"]
    if "checkpoint_path" in pipeline_config:
        args.checkpoint_path = pipeline_config["checkpoint_path"]
    if "transformer_path" in pipeline_config:
        args.transformer_path = pipeline_config["transformer_path"]
    if "text_encoder_model_name_or_path" in pipeline_config:
        args.text_encoder_model_name_or_path = pipeline_config["text_encoder_model_name_or_path"]
    if "spatial_upscaler_model_path" in pipeline_config:
        args.spatial_upscaler_model_path = pipeline_config["spatial_upscaler_model_path"]
    if "wav2vec_model_path" in pipeline_config:
        args.wav2vec_model_path = pipeline_config["wav2vec_model_path"]
    if "audio_proj_path" in pipeline_config:
        args.audio_proj_path = pipeline_config["audio_proj_path"]
    if "vocal_separator_model" in pipeline_config:
        args.vocal_separator_model = pipeline_config["vocal_separator_model"]
    if "wav2vec_feature_mode" in pipeline_config:
        args.wav2vec_feature_mode = pipeline_config["wav2vec_feature_mode"]
    if "window_range" in pipeline_config:
        args.window_range = ast.literal_eval(pipeline_config["window_range"])

    # 2. infer默认参数为空时，使用pipeline_config中的配置
    if "prompt_enhancer_image_caption_model_name_or_path" in pipeline_config:
        args.prompt_enhancer_image_caption_model_name_or_path = pipeline_config[
            "prompt_enhancer_image_caption_model_name_or_path"]
    if "prompt_enhancer_llm_model_name_or_path" in pipeline_config:
        args.prompt_enhancer_llm_model_name_or_path = pipeline_config["prompt_enhancer_llm_model_name_or_path"]
    if "prompt_enhancement_words_threshold" in pipeline_config:
        args.prompt_enhancement_words_threshold = pipeline_config["prompt_enhancement_words_threshold"]

    # 3. 生成相关参数：传入参数优先，如果为空则使用pipeline_config中的配置
    generation_params = [
        "height", "width", "num_frames", "frame_rate", "num_inference_steps",
        "guidance_scale", "stg_scale", "rescaling_scale", "stg_mode", "skip_block_list",
        "image_cond_noise_scale"
    ]

    for param in generation_params:
        if hasattr(args, param) and getattr(args, param) is None and param in pipeline_config:
            setattr(args, param, pipeline_config[param])

    # 更新其他配置参数
    if "precision" in pipeline_config:
        args.precision = pipeline_config["precision"]
    if "sampler" in pipeline_config:
        args.sampler = pipeline_config["sampler"]
    if "transformer_type" in pipeline_config:
        args.transformer_type = pipeline_config["transformer_type"]

    if isinstance(args.skip_block_list, int):
        args.skip_block_list = [int(args.skip_block_list)]
    elif isinstance(args.skip_block_list, List):
        args.skip_block_list = [int(i) for i in args.skip_block_list]

    return args