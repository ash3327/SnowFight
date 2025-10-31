from setuptools import setup

setup(
    name="gym_snowfight",
    version="0.0.2",
    install_requires=[
        "gymnasium==0.29.1",  # Use Gymnasium instead of the deprecated Gym
        "pygame==2.6.1"
    ],
)
