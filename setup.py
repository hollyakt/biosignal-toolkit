from setuptools import setup, find_packages

setup(
    name="biosignal",
    version="0.1.0",
    author="hollyakt",
    description="A Python library for biosignal processing: EEG, ECG, and accelerometer",
    long_description=open("README.md").read(),
    long_description_content_type="text/markdown",
    url="https://github.com/hollyakt/biosignal-toolkit",
    packages=find_packages(exclude=["tests*", "notebooks*"]),
    python_requires=">=3.9",
    install_requires=[
        "numpy>=1.24.0",
        "scipy>=1.11.0",
        "scikit-learn>=1.3.0",
        "matplotlib>=3.7.0",
        "pandas>=2.0.0",
    ],
    extras_require={
        "dev": ["pytest>=7.4.0", "pytest-cov>=4.1.0", "mne>=1.6.0"],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3.9",
        "Topic :: Scientific/Engineering :: Medical Science Apps.",
    ],
)
