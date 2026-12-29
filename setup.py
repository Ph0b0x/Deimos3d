from setuptools import find_packages, setup

setup(
    name="engine",
    version="1.0.0",
    description="Deimos3D: fun AI-assisted POC modular Python OpenGL 3.3 Core (ModernGL + Pygame) 3D engine",
    packages=find_packages(include=["engine", "engine.*"]),
    python_requires=">=3.9",
    install_requires=[
        "moderngl>=5.13.0",
        "pygame>=2.6.0",
        "numpy>=2.0.0",
    ],
)
