from gradio_client import Client, handle_file


client = Client("http://0.0.0.0:11238/",download_files='./tmp')
result = client.predict(
		image_path=handle_file('https://cdn-static.dupdub.com/frontend/dupdub-upload/671b0f86-e4e1-449c-af24-aec3b7e797ee/png/1740621019565.png'),
		prompt="",
		zh_prompt="",
		negative_prompt="low quality, worst quality, deformed, distorted, disfigured, motion smear, motion artifacts, fused fingers, bad anatomy, weird hand, ugl",
		generate_num=1,
		seed=42,
		num_frames=49,
		fps=25,
		target_width=1280,
		target_height=720,
		api_name="/generate"
)
print(result)