# Omni-Vibe Recommender

A high-dimensional vector recommendation engine built to map qualitative user moods into quantitative content recommendations. 

## Technical Overview
- **Data Engineering:** Utilizes a synthetic data generator to create a multi-dimensional matrix of 10,000+ content items across 11 distinct attributes (e.g., depth, violence, magic, character growth).
- **Core Engine:** Employs **Cosine Similarity** via `scikit-learn` to calculate the mathematical distance between user-defined "mood vectors" and library content.
- **Learning Loop:** Implements an **Exponential Moving Average (EMA)** feedback mechanism, allowing the system to refine user preferences in real-time through vector subtraction, preventing model drift.

## How to Run
1. Ensure Python 3.x is installed.
2. Install dependencies: `pip install pandas numpy scikit-learn`
3. Generate the library: `python generate_data.py`
4. Run the interactive engine: `python interactive_recommender.py`

## Project Philosophy
This project demonstrates an understanding of **High-Dimensional Vector Spaces**, **Data Normalization**, and **User-Experience Optimization**. It solves the "cold-start" problem of recommendation systems by allowing users to actively tune their preference weights rather than relying on black-box algorithms.

## Quantitative Features
* **Normalization:** Human-centric 0-5 ratings are normalized to a [0.0, 1.0] scale, ensuring statistical consistency.
* **Feedback Drift:** The engine uses a 0.3 learning rate to adjust preference vectors based on user negative reinforcement.
