# Data Mining Mini-Projects - Graph Mining, SVM, and Linear Algebra Tools

This directory contains several small projects around graph analysis on Hadoop and basic machine learning / linear algebra utilities. The code was originally written for coursework and has been reorganized here as a single project directory.

Main components:

- Hadoop MapReduce jobs for graph out-degree computation (`Degree/`) and PageRank (`PageRank/`).
- Binary classification with linear SVM trained by batch gradient descent (`bgd.py`) and stochastic gradient descent (`sgd.py`).
- Simple wrappers around SVD and eigen-decomposition for matrix analysis (`svd.py`, `eigh.py`).
- A small script for visualizing the relationship between PageRank scores and node degrees (`pagerank_degree.py`).