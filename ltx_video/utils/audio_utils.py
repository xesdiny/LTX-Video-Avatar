import logging
from typing import List, SupportsIndex, Union

import numpy
import torch
import os
import librosa
import numpy as np
import math
import torch.nn.functional as F
import subprocess
from einops import rearrange
from sat.training.utils import Timers
from transformers import Wav2Vec2Model
from transformers.modeling_outputs import BaseModelOutput
from transformers import Wav2Vec2FeatureExtractor
from audio_separator.separator import Separator
import soundfile as sf



class Wav2VecModel(Wav2Vec2Model):

    @torch.autocast('cuda')
    def forward(
            self,
            input_values,
            seq_len,
            attention_mask=None,
            mask_time_indices=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
    ):
        self.config.output_attentions = True

        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        extract_features = self.feature_extractor(input_values)
        extract_features = extract_features.transpose(1, 2)
        extract_features = linear_interpolation(extract_features, seq_len=seq_len)

        if attention_mask is not None:
            # compute reduced attention_mask corresponding to feature vectors
            attention_mask = self._get_feature_vector_attention_mask(
                extract_features.shape[1], attention_mask, add_adapter=False
            )

        hidden_states, extract_features = self.feature_projection(extract_features)
        hidden_states = self._mask_hidden_states(
            hidden_states,
            mask_time_indices=mask_time_indices,
            attention_mask=attention_mask,
        )

        encoder_outputs = self.encoder(
            hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = encoder_outputs[0]

        if self.adapter is not None:
            hidden_states = self.adapter(hidden_states)

        if not return_dict:
            return (hidden_states,) + encoder_outputs[1:]
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )

    def feature_extract(
            self,
            input_values,
            seq_len,
    ):
        extract_features = self.feature_extractor(input_values)
        extract_features = extract_features.transpose(1, 2)
        extract_features = linear_interpolation(extract_features, seq_len=seq_len)

        return extract_features

    def encode(
            self,
            extract_features,
            attention_mask=None,
            mask_time_indices=None,
            output_attentions=None,
            output_hidden_states=None,
            return_dict=None,
    ):
        self.config.output_attentions = True

        output_hidden_states = (
            output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if attention_mask is not None:
            # compute reduced attention_mask corresponding to feature vectors
            attention_mask = self._get_feature_vector_attention_mask(
                extract_features.shape[1], attention_mask, add_adapter=False
            )

        hidden_states, extract_features = self.feature_projection(extract_features)
        hidden_states = self._mask_hidden_states(
            hidden_states,
            mask_time_indices=mask_time_indices,
            attention_mask=attention_mask,
        )

        encoder_outputs = self.encoder(
            hidden_states,
            attention_mask=attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = encoder_outputs[0]

        if self.adapter is not None:
            hidden_states = self.adapter(hidden_states)

        if not return_dict:
            return (hidden_states,) + encoder_outputs[1:]
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


def translate_audio_tensor(audio_tensor: List[torch.Tensor],
                            output_path: str = None,
                            sample_rate: int = 16000):
    # 处理音频数据
    # 1. 将所有音频帧连接起来
    audio_concat = torch.cat([frame for frame in audio_tensor], dim=1)  # [1, N]
    # 2. 处理特殊情况pad
    if audio_tensor[-1].shape[1] == 0 and audio_concat.shape[1] % audio_tensor[0].shape[1] == 0:
        first_frame_size = audio_tensor[0].shape[1]
        audio_concat = torch.nn.functional.pad(audio_concat, (0, first_frame_size), "constant", 0.0)
    # 3. 转换为numpy数组并确保是正确的格式
    audio_numpy = audio_concat.numpy()
    # 如果是2D数组，取第一个通道
    if len(audio_numpy.shape) > 1:
        audio_numpy = audio_numpy[0]
    if output_path:
        # 4. 使用soundfile保存为wav文件
        sf.write(output_path, audio_numpy, sample_rate)
    return audio_numpy


def linear_interpolation(features, seq_len):
    features = features.transpose(1, 2)
    output_features = F.interpolate(features, size=seq_len, align_corners=True, mode="linear")
    return output_features.transpose(1, 2)


def resample_audio(input_audio_file: str, output_audio_file: str, sample_rate: int = 16000):
    p = subprocess.Popen(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            input_audio_file,
            "-ar",
            str(sample_rate),
            output_audio_file,
        ]
    )
    ret = p.wait()
    assert ret == 0, f"Resample audio failed! Input: {input_audio_file}, Output: {output_audio_file}"
    return output_audio_file


class MemoProcessAudio:
    def __init__(
            self,
            wav2vec_model: str,
            vocal_separator_model: str = None,
            wav2vec_proj_model: str = None,
            cache_dir: str = "./tmp/audio_preprocess",
            device: str = "cuda",
            window_range: SupportsIndex = (-2, 3),
            wav2vec_feature_mode: str = "all_hidden_status",
    ):
        """
        Initialize MemoProcessAudio with models and configurations.

        Args:
            wav2vec_model (str): Path to the pretrained Wav2Vec model.
            vocal_separator_model (str, optional): Path to the vocal separator model. Defaults to None.
            cache_dir (str, optional): Directory for cached files. Defaults to "".
            device (str, optional): Device to use ('cuda' or 'cpu'). Defaults to "cuda".
        """
        self.device = device
        self.cache_dir = cache_dir

        # Initialize Wav2Vec model and feature extractor
        self.audio_encoder = Wav2VecModel.from_pretrained(wav2vec_model).to(device=device)
        self.audio_encoder.feature_extractor._freeze_parameters()
        self.wav2vec_feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(wav2vec_model)

        # Initialize vocal separator if provided
        self.vocal_separator = None
        if vocal_separator_model is not None:
            os.makedirs(cache_dir, exist_ok=True)
            self.vocal_separator = Separator(
                log_level=logging.WARNING,
                output_dir=cache_dir,
                output_single_stem="vocals",
                use_soundfile=True,
                model_file_dir=os.path.dirname(vocal_separator_model),
                mdxc_params={"segment_size": 128, "override_model_segment_size": True, "batch_size": 1,
                             "overlap": 8, "pitch_shift": 0},
            )
            self.vocal_separator.load_model(os.path.basename(vocal_separator_model))
            assert self.vocal_separator.model_instance is not None, "Failed to load audio separation model."

        # Initialize audio projector adapter layer if provided
        self.audio_proj = None
        self.wav2vec_feature_mode = wav2vec_feature_mode

        if wav2vec_proj_model is not None:
            from ltx_video.models.audio_proj import AudioProjModel,AudioMLPProjModel
            if self.wav2vec_feature_mode == 'all_hidden_status':
                self.audio_proj = AudioProjModel.from_pretrained(
                    wav2vec_proj_model, subfolder="", use_safetensors=True).to(device=device)
            else:
                self.audio_proj = AudioMLPProjModel.from_pretrained(
                    wav2vec_proj_model, subfolder="", use_safetensors=True).to(device=device)
        self.window_range = window_range

    def __call__(
            self,
            wav_path: str = None,
            fps:  Union[int, List[int]] = 25,
            speech_np_array: numpy.ndarray = None,
            audio_feature: torch.Tensor = None,
            sample_rate: int = 16000,
            num_generated_frames_per_clip: int = -1,
            do_vocal_separator: bool = True,
            do_proj_adapter: bool = False,
            concat_surrounding_frames: bool = True,
            timers: Timers = None,
    ):
        """
        Process the audio file and extract audio embeddings.

        Args:
            wav_path (str): Path to the input audio file.
            fps (int): Frames per second for the audio processing.
            sample_rate (int, optional): Sampling rate for audio processing. Defaults to 16000.
            num_generated_frames_per_clip (int, optional): Number of generated frames per clip for padding. Defaults to -1.

        Returns:
            tuple: A tuple containing:
                - audio_emb (torch.Tensor): The processed audio embeddings.
                - audio_length (int): The length of the audio in frames.
        """
        assert wav_path is not None or speech_np_array is not None or audio_feature is not None, 'Input path or numpy or tensor  all None'
        if do_proj_adapter:
            assert self.audio_proj is not None and concat_surrounding_frames, 'Input do feature adapter must audio_proj is not None,and concat wav2vec'
        if wav_path is not None:
            assert os.path.isfile(wav_path), f'Input path:{wav_path} is not file.'
        # Perform vocal separation if applicable
        if timers is not None:
            timers("vocal separator").start()

        if self.vocal_separator is not None and do_vocal_separator and wav_path:
            vocal_audio_file = self.vocal_separator_wav(wav_path, sample_rate=sample_rate)
        else:
            vocal_audio_file = wav_path
        if timers is not None:
            timers("vocal separator").stop()
            timers("load audio").start()

        # Load audio and extract Wav2Vec features
        if vocal_audio_file:
            speech_array, sampling_rate = librosa.load(vocal_audio_file, sr=sample_rate)
        else:
            speech_array, sampling_rate = speech_np_array, sample_rate

        if speech_array is not None:

            audio_length = math.ceil(speech_array.size  / sample_rate * fps) if speech_array.ndim == 1 else max([math.ceil(len(d) / sample_rate * fps) for d in speech_array])
            audio_feature_np = np.squeeze(
                self.wav2vec_feature_extractor(speech_array, sampling_rate=sampling_rate,padding=True).input_values
            )
            audio_feature = torch.from_numpy(audio_feature_np).float().to(device=self.device)
        else:
            audio_length = math.ceil(audio_feature.shape[1] / sample_rate * fps)
            audio_feature = audio_feature.float().to(device=self.device)

        if timers is not None:
            timers("load audio").stop()
            timers("pad audio").start()

        # Pad audio features to match the required length
        if num_generated_frames_per_clip > 0 and audio_length % num_generated_frames_per_clip != 0:
            audio_feature = torch.nn.functional.pad(
                audio_feature,
                (
                    0,
                    (num_generated_frames_per_clip - audio_length % num_generated_frames_per_clip)
                    * (sample_rate // fps),
                ),
                "constant",
                0.0,
            )
            audio_length += num_generated_frames_per_clip - audio_length % num_generated_frames_per_clip
        if audio_feature.ndim < 2:
            audio_feature = audio_feature.unsqueeze(0)
        if timers is not None:
            timers("pad audio").stop()
            timers("extract wav2vec").start()
        # Extract audio embeddings
        with torch.no_grad():
            embeddings = self.audio_encoder(audio_feature, seq_len=audio_length, output_hidden_states=True)
        assert len(embeddings) > 0, "Failed to extract audio embeddings."
        if self.wav2vec_feature_mode == 'all_hidden_status':
            audio_emb = torch.stack(embeddings.hidden_states[1:], dim=2)# [b,num_frame,12,dim]
        else:
            audio_emb= embeddings.last_hidden_state.unsqueeze(2) # [b,num_frame,1,dim]
        if timers is not None:
            timers("extract wav2vec").stop()
            timers("concat embeddings").start()

        # Concatenate embeddings with surrounding frames return [b,num_frame,5,12,dim]
        if concat_surrounding_frames:
            audio_emb = self.efficient_concat_surrounding_frames(audio_emb, self.window_range)
            # overlap_audio_emb1 = self.concat_with_surrounding_frames(audio_emb.squeeze(0)).unsqueeze(0)
        if timers is not None:
            timers("concat embeddings").stop()
            timers("audio adapter proj").start()

        # feature adapter translation [b,num_frame,5,12,dim_1] -> [b,num_frame,32,dim_2]
        # feature adapter translation [b,num_frame,1,dim_1] -> [b,num_frame,1,dim_2]
        if do_proj_adapter:
            audio_emb = self.audio_proj(audio_emb.to(device=self.audio_proj.device, dtype=self.audio_proj.dtype))
        if audio_emb.ndim == 5:
            audio_emb = audio_emb.squeeze(2)
        if timers is not None:
            timers("audio adapter proj").stop()

        return audio_emb, audio_length


    def efficient_concat_surrounding_frames(self,wav2vec_feature: torch.Tensor, window_range: tuple = (-2, 3)):
        """
        高效的帧叠加实现
        Args:
            wav2vec_feature: shape为[b,f,l,d]的张量
            window_range: 窗口范围,默认(-2,3)产生[-2,-1,0,1,2]
        Returns:
            shape为[b,f,w,l,d]的张量,其中w是窗口大小
        """
        b, f, l, d = wav2vec_feature.shape
        device = wav2vec_feature.device

        # 生成偏移索引矩阵 [f, w]
        frame_indices = torch.arange(f, device=device)[:, None]  # [f, 1]
        offsets = torch.arange(window_range[0], window_range[1], device=device)[None, :]  # [1, w]
        indices = frame_indices + offsets  # [f, w]

        # 裁剪索引确保在有效范围内 [0, f-1]
        indices = torch.clamp(indices, 0, f - 1)  # [f, w]

        # 扩展维度以匹配广播
        indices = indices[None, :, :, None, None]  # [1, f, w, 1, 1]
        indices = indices.expand(b, f, -1, l, d)  # [b, f, w, l, d]

        # 准备用于gather的wav2vec_feature
        wav2vec_feature = wav2vec_feature[:, :, None]  # [b, f, 1, l, d]

        # 使用gather沿第1维(帧维度)采样
        result = torch.gather(wav2vec_feature.expand(-1, -1, indices.size(2), -1, -1),
                              dim=1,
                              index=indices)

        return result

    def concat_with_surrounding_frames(self, wav2vec_feature: torch.Tensor,
                                       window_range: SupportsIndex = (-2, 3)):
        '''
                wav2vec_feature: [f,l,d]
                window_range: (-2,3) => [-2,-1,0,1,2]
        '''
        audio_emb = wav2vec_feature.cpu().detach()
        concatenated_tensors = []
        for i in range(audio_emb.shape[0]):
            vectors_to_concat = [
                audio_emb[max(min(i + j, audio_emb.shape[0] - 1), 0)] for j in range(*window_range)
            ]
            concatenated_tensors.append(torch.stack(vectors_to_concat, dim=0))
        audio_emb = torch.stack(concatenated_tensors, dim=0).to(self.device)
        return audio_emb

    def vocal_separator_wav(self, wav_path: str,
                            resample=True,
                            sample_rate: int = 16000):
        assert self.vocal_separator is not None
        outputs = self.vocal_separator.separate(wav_path)
        assert len(outputs) > 0, f"Audio separation failed {wav_path=}."
        vocal_audio_file = outputs[0]
        if resample:
            vocal_audio_name, _ = os.path.splitext(vocal_audio_file)
            do_resample_vocal_audio_file = os.path.join(self.vocal_separator.output_dir, vocal_audio_file)
            vocal_audio_file = resample_audio(
                do_resample_vocal_audio_file,
                os.path.join(self.vocal_separator.output_dir, f"{vocal_audio_name}-{sample_rate}.wav"),
                sample_rate,
            )
            os.remove(do_resample_vocal_audio_file)
        return vocal_audio_file


@torch.no_grad()
def preprocess_audio(
        wav_path: str,
        fps: int,
        wav2vec_model: str,
        vocal_separator_model: str = None,
        cache_dir: str = "",
        device: str = "cuda",
        sample_rate: int = 16000,
        num_generated_frames_per_clip: int = -1,
):
    """
    Preprocess the audio file and extract audio embeddings.
    This function is kept for backward compatibility.
    It is recommended to use MemoProcessAudio class for new code.
    """
    processor = MemoProcessAudio(
        wav2vec_model=wav2vec_model,
        vocal_separator_model=vocal_separator_model,
        cache_dir=cache_dir,
        device=device,
    )
    return_tuple = processor(wav_path, fps, None, sample_rate, num_generated_frames_per_clip)

    if processor.vocal_separator is not None:
        del processor.vocal_separator
    del processor.audio_encoder
    del processor
    return return_tuple
