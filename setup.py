from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

setup(
    name="ltx-video",
    version="0.9.6",
    author="LTX Team",
    author_email="ltx@example.com",
    description="LTX Video Generation Package",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/Lightricks/LTX-Video",
    packages=find_packages(),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Topic :: Software Development :: Libraries :: Python Modules",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.1",
        "torchvision>=0.15.2",
        "accelerate>=0.27.2",
        "diffusers>=0.26.3",
        "numpy>=1.24.4",
        "omegaconf>=2.3.0",
        "Pillow>=10.2.0",
        "safetensors>=0.4.3",
        "transformers>=4.37.2",
        "xformers>=0.0.23.post1",
    ],
    package_data={
        "ltx_video": [
            "models/**/*",
            "pipelines/**/*",
            "schedulers/**/*",
            "utils/**/*",
        ]
    },
    include_package_data=True,
) 