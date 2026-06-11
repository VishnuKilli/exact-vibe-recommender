import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

# 1. Load data
df = pd.read_csv('content_library.csv')
features = ['depth', 'violence', 'romance', 'magic', 'action', 'comedy', 
            'psychological', 'mystery', 'horror', 'world_building', 'character_growth']

def get_recommendations(user_vibe_vector, format_pref):
    df_filtered = df[df['format'] == format_pref].copy()
    similarities = cosine_similarity([user_vibe_vector], df_filtered[features].values)
    df_filtered['similarity'] = similarities[0]
    return df_filtered.sort_values(by='similarity', ascending=False).head(5)

# 2. Normalize input (0-5 scale mapped to 0.0-1.0)
def get_user_vector():
    print(f"\nRate your interest in the following (0: None, 5: High):")
    user_vector = np.zeros(len(features))
    for i, trait in enumerate(features):
        rating = int(input(f" - {trait.capitalize()}: "))
        user_vector[i] = rating / 5.0
    return user_vector

# 3. Learning loop (EMA logic)
def adjust_vibe(current_vibe, disliked_item_vector, alpha=0.3):
    return (1 - alpha) * current_vibe - (alpha * disliked_item_vector)

# --- EXECUTION ---
print("--- Omni-Vibe Quant Engine v1.0 ---")
fmt = input("Enter format (anime/manga/manhwa/light_novel): ").strip()
vibe_vector = get_user_vector()

results = get_recommendations(vibe_vector, fmt)
print("\n Top 5 Recommendations:\n", results[['title', 'similarity']])

# Feedback loop
if input("\nDislike any? (y/n): ").lower() == 'y':
    idx_input = int(input("Enter index number to remove from preference: "))
    # Fetch original row vector from the dataset
    disliked_vector = df.loc[idx_input, features].values
    vibe_vector = adjust_vibe(vibe_vector, disliked_vector)
    
    print("\n--- Optimized Results ---")
    print(get_recommendations(vibe_vector, fmt)[['title', 'similarity']])