import torch
import argparse
from typing import Optional

def add_model_config_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """添加模型配置相关的参数"""
    # Directories
    parser.add_argument(
        "--ckpt_path",
        type=str,
        required=True,
        help="Path to a safetensors file that contains all model parts.",
    )
    parser.add_argument(
        "--safetensors_name",
        type=str,
        default="ltxv-2b-0.9.6-dev-04-25-audio.safetensors",
        help="Path to a safetensors file only .stem() .",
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
        "--stg_rescale",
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
        "--stg_skip_layers",
        type=str,
        default="19",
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
        default=0.025,
        help="Timestep for decoding noise",
    )
    parser.add_argument(
        "--decode_noise_scale",
        type=float,
        default=0.0125,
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
        default="worst quality, inconsistent motion, blurry, jittery, distorted",
        help="Negative prompt for undesired features",
    )

    # Prompts enhance
    parser.add_argument(
        "--prompt_enhancement_words_threshold",
        type=int,
        default=20,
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
        choices=["uniform", "linear-quadratic"],
        default=None,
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
    return args