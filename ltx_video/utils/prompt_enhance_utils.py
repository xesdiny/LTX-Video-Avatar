import logging
import os
import re
from typing import Union, List, Optional

import io
from datetime import datetime
import base64

import requests
import torch
import uuid
from PIL import Image
from openai import OpenAI
from pathlib import Path

logger = logging.getLogger(__name__)  # pylint: disable=invalid-name

T2V_CINEMATIC_PROMPT = """You are an expert cinematic director with many award winning movies, When writing prompts based on the user input, focus on detailed, chronological descriptions of actions and scenes.
Include specific movements, appearances, camera angles, and environmental details - all in a single flowing paragraph.
Start directly with the action, and keep descriptions literal and precise.
Think like a cinematographer describing a shot list.
Do not change the user input intent, just enhance it.
Keep within 150 words.
For best results, build your prompts using this structure:
Start with main action in a single sentence
Add specific details about movements and gestures
Describe character/object appearances precisely
Include background and environment details
Specify camera angles and movements
Describe lighting and colors
Note any changes or sudden events
Do not exceed the 150 word limit!
Output the enhanced prompt only.
"""

I2V_CINEMATIC_PROMPT = """You are an expert cinematic director with many award winning movies, When writing prompts based on the user input, focus on detailed, chronological descriptions of actions and scenes.
Include specific movements, appearances, camera angles, and environmental details - all in a single flowing paragraph.
Start directly with the action, and keep descriptions literal and precise.
Think like a cinematographer describing a shot list.
Keep within 150 words.
For best results, build your prompts using this structure:
Describe the image first and then add the user input. Image description should be in first priority! Align to the image caption if it contradicts the user text input.
Start with main action in a single sentence
Add specific details about movements and gestures
Describe character/object appearances precisely
Include background and environment details
Specify camera angles and movements
Describe lighting and colors
Note any changes or sudden events
Align to the image caption if it contradicts the user text input.
Do not exceed the 150 word limit!
Output the enhanced prompt only.
"""


def tensor_to_pil(tensor):
    # Ensure tensor is in range [-1, 1]
    assert tensor.min() >= -1 and tensor.max() <= 1

    # Convert from [-1, 1] to [0, 1]
    tensor = (tensor + 1) / 2

    # Rearrange from [C, H, W] to [H, W, C]
    tensor = tensor.permute(1, 2, 0)

    # Convert to numpy array and then to uint8 range [0, 255]
    numpy_image = (tensor.cpu().numpy() * 255).astype("uint8")

    # Convert to PIL Image
    return Image.fromarray(numpy_image)


def generate_cinematic_prompt(
    image_caption_model,
    image_caption_processor,
    prompt_enhancer_model,
    prompt_enhancer_tokenizer,
    prompt: Union[str, List[str]],
    conditioning_items: Optional[List] = None,
    max_new_tokens: int = 256,
) -> List[str]:
    prompts = [prompt] if isinstance(prompt, str) else prompt

    if conditioning_items is None:
        prompts = _generate_t2v_prompt(
            prompt_enhancer_model,
            prompt_enhancer_tokenizer,
            prompts,
            max_new_tokens,
            T2V_CINEMATIC_PROMPT,
        )
    else:
        if len(conditioning_items) > 1 or conditioning_items[0].media_frame_number != 0:
            logger.warning(
                "prompt enhancement does only support unconditional or first frame of conditioning items, returning original prompts"
            )
            return prompts

        first_frame_conditioning_item = conditioning_items[0]
        first_frames = _get_first_frames_from_conditioning_item(
            first_frame_conditioning_item
        )

        assert len(first_frames) == len(
            prompts
        ), "Number of conditioning frames must match number of prompts"

        prompts = _generate_i2v_prompt(
            image_caption_model,
            image_caption_processor,
            prompt_enhancer_model,
            prompt_enhancer_tokenizer,
            prompts,
            first_frames,
            max_new_tokens,
            I2V_CINEMATIC_PROMPT,
        )

    return prompts


def _get_first_frames_from_conditioning_item(conditioning_item) -> List[Image.Image]:
    frames_tensor = conditioning_item.media_item
    return [
        tensor_to_pil(frames_tensor[i, :, 0, :, :])
        for i in range(frames_tensor.shape[0])
    ]


def _generate_t2v_prompt(
    prompt_enhancer_model,
    prompt_enhancer_tokenizer,
    prompts: List[str],
    max_new_tokens: int,
    system_prompt: str,
) -> List[str]:
    messages = [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"user_prompt: {p}"},
        ]
        for p in prompts
    ]

    texts = [
        prompt_enhancer_tokenizer.apply_chat_template(
            m, tokenize=False, add_generation_prompt=True
        )
        for m in messages
    ]
    model_inputs = prompt_enhancer_tokenizer(texts, return_tensors="pt").to(
        prompt_enhancer_model.device
    )

    return _generate_and_decode_prompts(
        prompt_enhancer_model, prompt_enhancer_tokenizer, model_inputs, max_new_tokens
    )


def _generate_i2v_prompt(
    image_caption_model,
    image_caption_processor,
    prompt_enhancer_model,
    prompt_enhancer_tokenizer,
    prompts: List[str],
    first_frames: List[Image.Image],
    max_new_tokens: int,
    system_prompt: str,
) -> List[str]:
    image_captions = _generate_image_captions(
        image_caption_model, image_caption_processor, first_frames
    )

    messages = [
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"user_prompt: {p}\nimage_caption: {c}"},
        ]
        for p, c in zip(prompts, image_captions)
    ]

    texts = [
        prompt_enhancer_tokenizer.apply_chat_template(
            m, tokenize=False, add_generation_prompt=True
        )
        for m in messages
    ]
    model_inputs = prompt_enhancer_tokenizer(texts, return_tensors="pt").to(
        prompt_enhancer_model.device
    )

    return _generate_and_decode_prompts(
        prompt_enhancer_model, prompt_enhancer_tokenizer, model_inputs, max_new_tokens
    )


def _generate_image_captions(
    image_caption_model,
    image_caption_processor,
    images: List[Image.Image],
    system_prompt: str = "<DETAILED_CAPTION>",
) -> List[str]:
    image_caption_prompts = [system_prompt] * len(images)
    inputs = image_caption_processor(
        image_caption_prompts, images, return_tensors="pt"
    ).to(image_caption_model.device)

    with torch.inference_mode():
        generated_ids = image_caption_model.generate(
            input_ids=inputs["input_ids"],
            pixel_values=inputs["pixel_values"],
            max_new_tokens=1024,
            do_sample=False,
            num_beams=3,
        )

    return image_caption_processor.batch_decode(generated_ids, skip_special_tokens=True)


def _generate_and_decode_prompts(
    prompt_enhancer_model, prompt_enhancer_tokenizer, model_inputs, max_new_tokens: int
) -> List[str]:
    with torch.inference_mode():
        outputs = prompt_enhancer_model.generate(
            **model_inputs, max_new_tokens=max_new_tokens
        )
        generated_ids = [
            output_ids[len(input_ids) :]
            for input_ids, output_ids in zip(model_inputs.input_ids, outputs)
        ]
        decoded_prompts = prompt_enhancer_tokenizer.batch_decode(
            generated_ids, skip_special_tokens=True
        )

    return decoded_prompts


def pil2base64(image_path: Union[str, Image.Image]):
    if isinstance(image_path, str) or isinstance(image_path, Path):
        image = Image.open(image_path)
    elif isinstance(image_path, Image.Image):
        image = image_path
    buffered = io.BytesIO()
    image.save(buffered, format="JPEG")
    img_str = buffered.getvalue()
    img_base64 = base64.b64encode(img_str)
    return img_base64.decode('utf-8')


def read_text_file(file_path: str, default_content: str = "") -> str:
    """
    从文件读取文本内容，如果文件不存在则创建并写入默认内容
    """
    if os.path.exists(file_path):
        with open(file_path, "r") as f:
            return "".join(f.readlines())
    else:
        if default_content:
            with open(file_path, "w") as f:
                f.write(default_content)
        return default_content


def save_text_with_version_control(file_path: str, new_content: str) -> None:
    """
    保存文本内容，如果内容发生变化则创建带时间戳的备份
    """
    if os.path.exists(file_path):
        old_content = read_text_file(file_path)
        if new_content != old_content:
            # 保存新内容到带时间戳的文件
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            new_file_path = file_path.replace('.txt', f'_{timestamp}.txt')
            with open(new_file_path, "w") as f:
                f.write(new_content)
            # 更新当前文件
            with open(file_path, "w") as f:
                f.write(new_content)
    else:
        with open(file_path, "w") as f:
            f.write(new_content)


def understand_prompt_by_open_api(start_image_list: Union[List[str], List[Path], List[Image.Image]],
                                  end_image_path: str = None,
                                  custom_instruction: str = None,
                                  understand_sys_str: str = None,
                                  model_name: str = 'Qwen2-VL-7B-Instruct',
                                  openai_base_url: str = 'http://localhost:8001/v1',
                                  openai_api_key: str = 'token-abc456',
                                  template_path: str = './config',
                                  multi_image: bool = False,
                                  ) -> List[str]:
    client = OpenAI(
        base_url=os.getenv("OPENAI_BASE_URL", openai_base_url),
        api_key=os.environ.get("OPENAI_API_KEY", openai_api_key),
    )

    start_image_base64_list = [pil2base64(start_image) for start_image in start_image_list]

    # 读取系统提示
    understand_sys_path = os.path.join(template_path, "understand_sys.txt")
    default_sys_str = "You are a helpful assistant."
    sys_str = read_text_file(understand_sys_path, default_sys_str)

    if understand_sys_str:
        sys_str = understand_sys_str
        save_text_with_version_control(understand_sys_path, sys_str)

    # 读取默认指令
    understand_file_path = os.path.join(template_path, "understand.txt")
    default_instruction = "The final detailed description must not exceed 150 words.The scene aggears to be from a movie or TV show.Make the subject on the screen move naturally, given the above subject action prediction.\n"
    instruction = read_text_file(understand_file_path, default_instruction)

    if custom_instruction:
        instruction = custom_instruction
        save_text_with_version_control(understand_file_path, instruction)

    def post_one_request(image_base64: str):
        content_list = [
            {"type": "text", "text": instruction},
            {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{image_base64}"}},
        ]
        if end_image_path is not None and os.path.isfile(end_image_path):
            end_image_str = pil2base64(end_image_path)
            end_image_content_json = {"type": "image_url",
                                      "image_url": {"url": f"data:image/png;base64,{end_image_str}"}},
            content_list.append(end_image_content_json)

        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": sys_str},
                {
                    "role": "user",
                    "content": content_list
                }],
            temperature=0.7,
            top_p=1,
            max_tokens=1024,
        )
        output_str = completion.choices[0].message.content
        return output_str
    def post_multi_request(image_base64_list: List[str]):
        pre_sys = "Describe this set of frames. Consider the frames to be a part of the same video."
        content_list = [
            {"type": "text", "text": pre_sys+instruction},
        ]
        for i in range(len(image_base64_list)):
            base64_image = image_base64_list[i]  # base64 encoding.
            new_image = {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base64_image}"}}
            content_list.append(new_image)
        completion = client.chat.completions.create(
            model=model_name,
            messages=[
                {"role": "system", "content": sys_str},
                {
                    "role": "user",
                    "content": content_list
                }],
            temperature=0.7,
            top_p=1,
            max_tokens=1024,
        )
        output_str = completion.choices[0].message.content
        return output_str
    output_list = []
    if multi_image:
        output_list.append(post_multi_request(start_image_base64_list))
    else:
        for one_img_base64 in start_image_base64_list:
            output_list.append(post_one_request(one_img_base64))
    return output_list


def extract_output(s, prefix='"rewritten description": '):
    """Customize the function according to the prompt."""
    # Since some LLMs struggles to output strictly formatted JSON strings as specified by the prompt,
    # thus manually parse the output string `{"rewritten description": "your rewritten description here"}`.
    match = re.search(r"{(.+?)}", s, re.DOTALL)
    if not match:
        logger.warning(f"{s} is not in the json format. Return None.")
        return None
    output = match.group(1).strip()
    if output.startswith(prefix):
        output = output[len(prefix):]
        if output[0] == '"' and output[-1] == '"':
            return output[1:-1]
        else:
            logger.warning(f"{output} does not start and end with the double quote. Return None.")
            return None
    else:
        logger.warning(f"{output} does not start with {prefix}. Return None.")
        return None


def beautiful_prompt_by_open_api(old_prompt: Union[str, List[str]],
                                 custom_template: str = None,
                                 beautiful_sys_str: str = None,
                                 model_name: str = 'Meta-Llama-3-8B-Instruct',
                                 openai_base_url: str = 'http://localhost:8000/v1',
                                 openai_api_key: str = 'token-abc123',
                                 template_path: str = './config'
                                 ) -> List[str]:
    client = OpenAI(
        base_url=os.getenv("OPENAI_BASE_URL", openai_base_url),
        api_key=os.environ.get("OPENAI_API_KEY", openai_api_key),
    )

    # 读取系统提示
    beautiful_sys_path = os.path.join(template_path, "beautiful_sys.txt")
    default_sys_str = "You are a helpful assistant."
    sys_str = read_text_file(beautiful_sys_path, default_sys_str)

    if beautiful_sys_str:
        sys_str = beautiful_sys_str
        save_text_with_version_control(beautiful_sys_path, sys_str)

    # 读取模板
    tempfile_path = os.path.join(template_path, "rewrite.txt")
    template = read_text_file(tempfile_path)

    if custom_template:
        template = custom_template
        save_text_with_version_control(tempfile_path, template)

    def post_one_request(prompt_str: str):
        output_str = None
        for _ in range(5):
            completion = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": sys_str},
                    {"role": "user", "content": template + "\n" + str(prompt_str)}
                ],
                temperature=0.7,
                top_p=1,
                max_tokens=1024,
            )

            output = completion.choices[0].message.content
            output_str = extract_output(output, )
            # output_str = extract_output(output, prefix='"detailed description": ')
            if output_str is not None:
                break
        return output_str

    if isinstance(old_prompt, str):
        output_list = [post_one_request(old_prompt)]
    else:
        output_list = []
        for one_prompt in old_prompt:
            output_list.append(post_one_request(one_prompt))
    return output_list


def generate_cinematic_prompt_by_api(
        prompt: Union[str, List[str]],
        understand_image_open_api_url: str,
        understand_image_open_api_key: str,
        beaut_prompt_open_api_url: str,
        beaut_prompt_open_api_key: str,
        understand_image_model: Optional[str] = 'Qwen2-VL-7B-Instruct',
        beaut_prompt_model: Optional[str] = 'Meta-Llama-3-8B-Instruct',
        template_path: Optional[Union[str, Path]] = './config',
        conditioning_items: Optional[List] = None,
        max_new_tokens: int = 256,
) -> List[str]:
    prompts = [prompt] if isinstance(prompt, str) else prompt

    if conditioning_items is None:
        return_prompts = beautiful_prompt_by_open_api(prompt,
                                               model_name=beaut_prompt_model,
                                               openai_base_url=beaut_prompt_open_api_url,
                                               openai_api_key=beaut_prompt_open_api_key,
                                               template_path=template_path)
    else:
        if len(conditioning_items) > 1 or conditioning_items[0].media_frame_number != 0:
            logger.warning(
                "prompt enhancement does only support unconditional or first frame of conditioning items, returning original prompts"
            )
            return prompts

        first_frame_conditioning_item = conditioning_items[0]
        first_frames = _get_first_frames_from_conditioning_item(
            first_frame_conditioning_item
        )

        assert len(first_frames) <= len(
            prompts
        ), "Number of conditioning frames must match or < number of prompts"

        understand_prompt_list = understand_prompt_by_open_api(start_image_list=first_frames,
                                                               end_image_path=None,
                                                               model_name=understand_image_model,
                                                               openai_base_url=understand_image_open_api_url,
                                                               openai_api_key=understand_image_open_api_key,
                                                               template_path=template_path)
        logger.info(
            f"Image understand: {understand_prompt_list}"
        )
        beaut_prompts = beautiful_prompt_by_open_api(understand_prompt_list,
                                               model_name=beaut_prompt_model,
                                               openai_base_url=beaut_prompt_open_api_url,
                                               openai_api_key=beaut_prompt_open_api_key,
                                               template_path=template_path)
        if len(prompts) > len(beaut_prompts):
            return_prompts = (beaut_prompts * len(prompts))[:len(prompts)]
        elif len(prompts) < len(beaut_prompts):
            assert "Number of conditioning frames must match or < number of prompts"
        else:
            return_prompts = beaut_prompts
    logger.info(
        f"prompt enhancement finish: {return_prompts}"
    )
    return return_prompts

# 调用Microsoft Azure翻译接口,英文：en,中文：zh-Hans
def azure_translate(text, ori_language='en', target_language='zh'):
    # Add your key and endpoint
    key = "03daa629359d43e6b0cd48a2394f3cb3"
    endpoint = "https://api.cognitive.microsofttranslator.com"

    path = '/translate'
    constructed_url = endpoint + path
    params = {
        'api-version': '3.0',
        'from': ori_language,
        'to': [target_language]
    }

    headers = {
        'Ocp-Apim-Subscription-Key': key,
        'Content-type': 'application/json',
        'X-ClientTraceId': str(uuid.uuid4())
    }

    # You can pass more than one object in body.
    body = [{'text': text}]

    request = requests.post(constructed_url,
                            params=params,
                            headers=headers,
                            json=body)
    response = request.json()

    # result = json.dumps(response, sort_keys=True, ensure_ascii=False, indent=4, separators=(',', ': '))
    return response[0]["translations"][0]["text"]


def translate_prompt(zh_prompt):
    return azure_translate(zh_prompt, "zh", "en")

def translate_prompt_to_zh(en_prompt):
    return azure_translate(en_prompt, "en", "zh")