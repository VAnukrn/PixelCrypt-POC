from setuptools import setup, find_packages

setup(
    name="pixelcrypt",
    version="2.0.0",
    author="VAnukrn",
    packages=find_packages(include=["pixelcrypt", "pixelcrypt.*"]),
    install_requires=[
        "numpy",
        "zstandard",
    ],
    entry_points={
        'console_scripts': [
            'pxc=pixelcrypt.cli:main',
        ],
    },
)
