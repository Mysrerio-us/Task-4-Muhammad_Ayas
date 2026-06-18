"""
Optional setup.py — allows  pip install -e .  for development.
"""

from setuptools import setup, find_packages

with open("README.md", encoding="utf-8") as f:
    long_description = f.read()

with open("requirements.txt", encoding="utf-8") as f:
    requirements = [
        line.strip()
        for line in f
        if line.strip() and not line.startswith("#")
    ]

setup(
    name="vision-ai",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Image & Text Recognition Pipeline — DecodeLabs Project 4",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-username/vision-ai",
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.10",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "visionai=main:main",
        ],
    },
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
)
