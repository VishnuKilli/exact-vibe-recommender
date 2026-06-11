import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

# Load the matrix
df = pd.read_csv('content_library.csv')
print(f"DEBUG: Loaded {len(df)} items from CSV.") # New debug line

features = ['depth', 'violence', 'romance', 'magic', 'action', 'comedy', 
            'psychological', 'mystery', 'horror', 'world_building', 'character_growth']

def get_recommendations(user_vibe_vector, format_pref=None, top_n=5):
    df_filtered = df.copy()
    if format_pref:
        df_filtered = df_filtered[df_filtered['format'] == format_pref]
    
    print(f"DEBUG: Items after filtering: {len(df_filtered)}") # New debug line
    
    if len(df_filtered) == 0:
        return "No items found for this format!"

    similarities = cosine_similarity([user_vibe_vector], df_filtered[features].values)
    df_filtered['similarity'] = similarities[0]
    
    return df_filtered.sort_values(by='similarity', ascending=False).head(top_n)

# Example Vibe
my_vibe = [0.9, 0.9, 0.1, 0.2, 0.9, 0.0, 0.9, 0.5, 0.8, 0.8, 0.9]

recommendations = get_recommendations(my_vibe, format_pref='manga', top_n=5)

print("\n🎯 Top Recommendations for your Vibe:")
print(recommendations[['title', 'format', 'similarity']])