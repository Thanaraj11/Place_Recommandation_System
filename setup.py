from setuptools import setup, find_packages

setup(
    name="place-recommender",
    version="1.0.0",
    author="Your Name",
    description="Hybrid place recommendation system with weather integration",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "pandas>=1.3.0",
        "numpy>=1.21.0",
        "scikit-learn>=1.0.0",
        "scipy>=1.7.0",
        "requests>=2.26.0",
        "pydantic>=1.8.0",
    ],
)