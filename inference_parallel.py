import argparse
import os
from datetime import datetime
from pathlib import Path
import functools

import torch
import torch.distributed as dist
from diffusers.utils import logging
from typing import Optional, List, Union, Dict, Any, Tuple

import imageio
import numpy as np

from arguments import get_args
from inference import create_ltx_video_pipeline, calculate_padding, prepare_conditioning, \
    get_unique_filename, seed_everething
from ltx_video.pipelines.pipeline_ltx_video import LTXVideoPipeline
from ltx_video.utils.skip_layer_strategy import SkipLayerStrategy

from xfuser.core.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
    get_classifier_free_guidance_world_size,
    get_classifier_free_guidance_rank,
    get_cfg_group,
)

from ltx_video.utils.torch_utils import get_device

logger = logging.get_logger("LTX-Video")


def parallelize_ltx(factory: LTXVideoPipeline):
    """为ltx添加分布式处理能力，实现CFG并行"""

    transformer = factory.transformer
    original_forward = transformer.forward

    @functools.wraps(transformer.__class__.forward)
    def new_forward(
            self,
            hidden_states: torch.Tensor,
            indices_grid: torch.Tensor,
            encoder_hidden_states: Optional[torch.Tensor] = None,
            timestep: Optional[torch.LongTensor] = None,
            class_labels: Optional[torch.LongTensor] = None,
            cross_attention_kwargs: Dict[str, Any] = None,
            attention_mask: Optional[torch.Tensor] = None,
            encoder_attention_mask: Optional[torch.Tensor] = None,
            audio_feature_embeds: Optional[torch.Tensor] = None,
            audio_feature_attention_mask: Optional[torch.Tensor] = None,
            skip_layer_mask: Optional[torch.Tensor] = None,
            skip_layer_strategy: Optional[SkipLayerStrategy] = None,
            return_dict: bool = True,
    ):
        # 1. 对输入进行分片
        hidden_states = torch.chunk(hidden_states, get_classifier_free_guidance_world_size(), dim=0)[
            get_classifier_free_guidance_rank()]

        indices_grid = torch.chunk(indices_grid, get_classifier_free_guidance_world_size(), dim=0)[
            get_classifier_free_guidance_rank()]

        if audio_feature_embeds is not None:
            audio_feature_embeds = torch.chunk(audio_feature_embeds, get_classifier_free_guidance_world_size(), dim=0)[
                get_classifier_free_guidance_rank()]

        if timestep.ndim > 0:
            timestep = torch.chunk(timestep, get_classifier_free_guidance_world_size(), dim=0)[
                get_classifier_free_guidance_rank()]

        if encoder_hidden_states is not None:
            if isinstance(encoder_hidden_states, tuple):
                encoder_hidden_states = list(encoder_hidden_states)
                for i in range(len(encoder_hidden_states)):
                    if isinstance(encoder_hidden_states[i], torch.Tensor):
                        chunks = torch.chunk(encoder_hidden_states[i], get_classifier_free_guidance_world_size(), dim=0)
                        encoder_hidden_states[i] = chunks[get_classifier_free_guidance_rank()]
                    elif isinstance(encoder_hidden_states[i], List):
                        element_list = encoder_hidden_states[i]
                        for j in range(len(element_list)):
                            chunks = torch.chunk(element_list[j], get_classifier_free_guidance_world_size(), dim=0)
                            element_list[j] = chunks[get_classifier_free_guidance_rank()]
                encoder_hidden_states = tuple(encoder_hidden_states)
            else:
                encoder_hidden_states = \
                torch.chunk(encoder_hidden_states, get_classifier_free_guidance_world_size(), dim=0)[
                    get_classifier_free_guidance_rank()]

        if attention_mask is not None:
            attention_mask = torch.chunk(attention_mask, get_classifier_free_guidance_world_size(), dim=0)[
                get_classifier_free_guidance_rank()]

        if encoder_attention_mask is not None:
            encoder_attention_mask = \
            torch.chunk(encoder_attention_mask, get_classifier_free_guidance_world_size(), dim=0)[
                get_classifier_free_guidance_rank()]

        if skip_layer_mask is not None:
            skip_layer_mask = torch.chunk(skip_layer_mask, get_classifier_free_guidance_world_size(), dim=1)[
                get_classifier_free_guidance_rank()]

        if audio_feature_attention_mask is not None:
            audio_feature_attention_mask = \
            torch.chunk(audio_feature_attention_mask, get_classifier_free_guidance_world_size(), dim=0)[
                get_classifier_free_guidance_rank()]

        # 2. 执行原始forward
        output = original_forward(
            hidden_states=hidden_states,
            indices_grid=indices_grid,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            class_labels=class_labels,
            cross_attention_kwargs=cross_attention_kwargs,
            attention_mask=attention_mask,
            encoder_attention_mask=encoder_attention_mask,
            skip_layer_mask=skip_layer_mask,
            skip_layer_strategy=skip_layer_strategy,
            return_dict=return_dict,
            audio_feature_embeds=audio_feature_embeds,
            audio_feature_attention_mask=audio_feature_attention_mask,
        )

        # 3. 收集并合并结果
        return_dict = not isinstance(output, tuple)
        sample = output[0].contiguous()
        sample = get_cfg_group().all_gather(sample, dim=0)
        if return_dict:
            return output.__class__(sample, *output[1:])
        return (sample, *output[1:])

    new_forward = new_forward.__get__(transformer)
    transformer.forward = new_forward


def main():
    args = get_args()
    assert args.stg_scale > 0, "Parallel need 3 or 4 node due to use cfg + stg ."
    # 1. 初始化分布式环境
    dist.init_process_group("nccl")
    init_distributed_environment(rank=dist.get_rank(), world_size=dist.get_world_size())
    # 2. 初始化模型并行
    assert dist.get_world_size() in [3, 4]  # CFG+STG 并行需要3/4个进程
    classifier_free_guidance_degree = 3

    if args.wav_path is not None and args.wav2vec_model_path is not None and args.audio_proj_path is not None:
        classifier_free_guidance_degree += 1
    initialize_model_parallel(
        sequence_parallel_degree=1,
        ulysses_degree=1,
        classifier_free_guidance_degree=classifier_free_guidance_degree,
    )

    world_size = dist.get_world_size()
    rank = dist.get_rank()

    logger.info(f"Initializing process group... Rank: {rank}/{world_size}")

    try:
        if isinstance(args.prompt, List):
            prompt_word_count = min(len(s.split()) for s in args.prompt)
        else:
            prompt_word_count = len(args.prompt.split())
        enhance_prompt = (
                args.prompt_enhancement_words_threshold > 0
                and prompt_word_count < args.prompt_enhancement_words_threshold
        )

        # 3. 创建pipeline并添加分布式能力
        factory = create_ltx_video_pipeline(
            ckpt_path=args.ckpt_path,
            safetensors_name=args.safetensors_name,
            precision=args.precision,
            text_encoder_model_name_or_path=args.text_encoder_model_name_or_path,
            sampler=args.sampler,
            device='cuda:{}'.format(rank) if rank > -1 else 'cpu',
            offload_to_cpu=args.offload_to_cpu,
            enhance_prompt=enhance_prompt,
            prompt_enhancer_api=args.prompt_enhancer_api,
            prompt_enhancer_image_caption_model_name_or_path=args.prompt_enhancer_image_caption_model_name_or_path,
            prompt_enhancer_llm_model_name_or_path=args.prompt_enhancer_llm_model_name_or_path,
            transformer_path=args.transformer_path,
            transformer_type=args.transformer_type,
            wav2vec_model_path=args.wav2vec_model_path,
            audio_proj_path=args.audio_proj_path,
        )

        parallelize_ltx(factory)

        # 4. 执行推理
        infer(factory=factory, args=args, rank=rank)

    except Exception as e:
        logger.error(f"Error in rank {rank}: {str(e)}")
        raise e
    finally:
        dist.destroy_process_group()


def infer(
        factory: LTXVideoPipeline,
        args: argparse.Namespace,
        rank: int,
):
    # 1. 设置随机种子
    if args.seed is not None:
        seed_everething(args.seed)

    # 2. 设置输出目录
    output_dir = (
        Path(args.output_path)
        if args.output_path
        else Path(f"outputs/{datetime.today().strftime('%Y-%m-%d')}")
    )
    if rank == 0:  # 只在主进程创建目录
        output_dir.mkdir(parents=True, exist_ok=True)

    # 3. 调整维度
    height_padded = ((args.height - 1) // 32 + 1) * 32
    width_padded = ((args.width - 1) // 32 + 1) * 32
    num_frames_padded = ((args.num_frames - 2) // 8 + 1) * 8 + 1

    padding = calculate_padding(args.height, args.width, height_padded, width_padded)

    if rank == 0:
        logger.warning(
            f"Padded dimensions: {height_padded}x{width_padded}x{num_frames_padded}"
        )

    # 4. 处理提示词增强
    if isinstance(args.prompt, List):
        prompt_word_count = min(len(s.split()) for s in args.prompt)
    else:
        prompt_word_count = len(args.prompt.split())

    enhance_prompt = (
            args.prompt_enhancement_words_threshold > 0
            and prompt_word_count < args.prompt_enhancement_words_threshold
    )

    if args.prompt_enhancement_words_threshold > 0 and not enhance_prompt and rank == 0:
        logger.info(
            f"Prompt has {prompt_word_count} words, which exceeds the threshold of {args.prompt_enhancement_words_threshold}. Prompt enhancement disabled."
        )

    # 5. 准备条件输入
    conditioning_items = None
    if args.conditioning_media_paths:
        if not args.conditioning_strengths:
            args.conditioning_strengths = [1.0] * len(args.conditioning_media_paths)
        if not args.conditioning_start_frames:
            raise ValueError(
                "If `conditioning_media_paths` is provided, "
                "`conditioning_start_frames` must also be provided"
            )
        if len(args.conditioning_media_paths) != len(args.conditioning_strengths) or len(
                args.conditioning_media_paths
        ) != len(args.conditioning_start_frames):
            raise ValueError(
                "`conditioning_media_paths`, `conditioning_strengths`, "
                "and `conditioning_start_frames` must have the same length"
            )
        if any(s < 0 or s > 1 for s in args.conditioning_strengths):
            raise ValueError("All conditioning strengths must be between 0 and 1")
        if any(f < 0 or f >= args.num_frames for f in args.conditioning_start_frames):
            raise ValueError(
                f"All conditioning start frames must be between 0 and {args.num_frames - 1}"
            )

        conditioning_items = prepare_conditioning(
            conditioning_media_paths=args.conditioning_media_paths,
            conditioning_strengths=args.conditioning_strengths,
            conditioning_start_frames=args.conditioning_start_frames,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            padding=padding,
            pipeline=factory,
        )

    # 6. 设置空间时序引导
    skip_block_list = [int(x.strip()) for x in args.stg_skip_layers.split(",")]
    if args.stg_mode.lower() == "stg_av" or args.stg_mode.lower() == "attention_values":
        skip_layer_strategy = SkipLayerStrategy.AttentionValues
    elif args.stg_mode.lower() == "stg_as" or args.stg_mode.lower() == "attention_skip":
        skip_layer_strategy = SkipLayerStrategy.AttentionSkip
    elif args.stg_mode.lower() == "stg_r" or args.stg_mode.lower() == "residual":
        skip_layer_strategy = SkipLayerStrategy.Residual
    elif args.stg_mode.lower() == "stg_t" or args.stg_mode.lower() == "transformer_block":
        skip_layer_strategy = SkipLayerStrategy.TransformerBlock
    else:
        raise ValueError(f"Invalid spatiotemporal guidance mode: {args.stg_mode}")

    # 7. 准备pipeline输入
    sample = {
        "prompt": args.prompt,
        "prompt_attention_mask": None,
        "negative_prompt": args.negative_prompt,
        "negative_prompt_attention_mask": None,

    }
    print(f"[rank {rank}] {args.wav_path=}")
    if args.wav_path is not None:
        sample["wav_path"] = args.wav_path

    device = factory._execution_device or get_device()
    if isinstance(args.seed, int):
        generator = torch.Generator(device=device).manual_seed(args.seed)
    elif isinstance(args.seed, List):
        generator = [
            torch.Generator(device=device).manual_seed(i)
            for i in args.seed
        ]
    else:
        raise ValueError(
            f"input seed {args.seed} is Illegal."
        )
    print(f"{args=}")
    # 8. 执行推理
    images = factory(
        num_inference_steps=args.num_inference_steps,
        num_images_per_prompt=args.num_images_per_prompt,
        guidance_scale=args.guidance_scale,
        audio_guidance_scale_start=args.audio_guidance_scale_start,
        audio_guidance_scale_end=args.audio_guidance_scale_end,
        audio_start_percent=args.audio_start_percent,
        audio_end_percent=args.audio_end_percent,
        skip_layer_strategy=skip_layer_strategy,
        skip_block_list=skip_block_list,
        stg_scale=args.stg_scale,
        do_rescaling=args.stg_rescale != 1,
        rescaling_scale=args.stg_rescale,
        generator=generator,
        output_type="pt",
        callback_on_step_end=None,
        height=height_padded,
        width=width_padded,
        num_frames=num_frames_padded,
        frame_rate=args.frame_rate,
        **sample,
        conditioning_items=conditioning_items,
        is_video=True,
        vae_per_channel_normalize=True,
        image_cond_noise_scale=args.image_cond_noise_scale,
        decode_timestep=args.decode_timestep,
        decode_noise_scale=args.decode_noise_scale,
        mixed_precision=(args.precision == "mixed_precision"),
        offload_to_cpu=args.offload_to_cpu,
        device=device,
        enhance_prompt=enhance_prompt,
        prompt_enhancer_api=args.prompt_enhancer_api,
        prompt_enhancer_image_caption_model_openapi_url=args.prompt_enhancer_image_caption_model_openapi_url,
        prompt_enhancer_image_caption_model_openapi_key=args.prompt_enhancer_image_caption_model_openapi_key,
        text_encoder_max_tokens=256,
        stochastic_sampling=args.stochastic_sampling,
        transformer_type=args.transformer_type,
    ).images

    if rank == 0:
        # 9. 裁剪填充的图像到所需分辨率和帧数(只在主进程执行)
        (pad_left, pad_right, pad_top, pad_bottom) = padding
        pad_bottom = -pad_bottom
        pad_right = -pad_right
        if pad_bottom == 0:
            pad_bottom = images.shape[3]
        if pad_right == 0:
            pad_right = images.shape[4]
        images = images[:, :, :args.num_frames, pad_top:pad_bottom, pad_left:pad_right]

        # 10. 保存输出(只在主进程执行)
        output_filename_list = []
        for i in range(images.shape[0]):
            video_np = images[i].permute(1, 2, 3, 0).cpu().float().numpy()
            video_np = (video_np * 255).astype(np.uint8)
            fps = args.frame_rate
            height, width = video_np.shape[1:3]
            if isinstance(args.prompt, str):
                prompt_str = args.prompt
            elif isinstance(args.prompt, List):
                prompt_str = args.prompt[i] if i < len(args.prompt) else args.prompt[-1]
            if isinstance(args.seed, int):
                seed_int = args.seed
            elif isinstance(args.seed, List):
                seed_int = args.seed[i] if i < len(args.seed) else args.seed[-1]
            if video_np.shape[0] == 1:
                output_filename = get_unique_filename(
                    f"image_output_{i}",
                    ".png",
                    prompt=prompt_str,
                    seed=seed_int,
                    resolution=(height, width, args.num_frames),
                    dir=output_dir,
                )
                imageio.imwrite(output_filename, video_np[0])
            else:
                output_filename = get_unique_filename(
                    f"video_output_{i}",
                    ".mp4",
                    prompt=prompt_str,
                    seed=seed_int,
                    resolution=(height, width, args.num_frames),
                    dir=output_dir,
                )

                with imageio.get_writer(output_filename, fps=fps) as video:
                    for frame in video_np:
                        video.append_data(frame)

                if args.wav_path is not None:
                    resolution_str = f'{width}x{height}'
                    save_has_audio_video_path = str(output_filename).replace('.mp4', '_has_audio.mp4')
                    obs_wav_path = args.wav_path[0] if isinstance(args.wav_path, list) else args.wav_path
                    os.system(
                        f"ffmpeg -i '{output_filename}'  -i '{obs_wav_path}' -s {resolution_str} -vcodec libx264 -acodec aac -crf 18 -shortest '{save_has_audio_video_path}' -y")
                    logger.warning(f"Output align audio wav saved to {save_has_audio_video_path}")
                    output_filename = save_has_audio_video_path
            output_filename_list.append(output_filename)
        logger.warning(f"Output saved to {output_dir}")
        return output_filename_list
    else:
        return None


if __name__ == "__main__":
    main()