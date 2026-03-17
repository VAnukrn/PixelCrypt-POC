from setuptools import setup, find_packages

setup(
    name="pixelcrypt",
    version="1.0.1",
    author="VAnukrn",
    packages=find_packages(),
    install_requires=[
        "numpy",
    ],
    entry_points={
        'console_scripts': [
            'pxc=pixelcrypt.cli:main',
        ],
    },
)