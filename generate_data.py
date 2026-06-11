import pandas as pd
import numpy as np

print("🚀 Initializing Multi-Dimensional Dataset Generation Pipeline...")

# 1. Base real-world iconic titles across formats to anchor the matrix quality
real_anchors = [
    # Format: [Title, Format, depth, violence, romance, magic, action, comedy, psychological, mystery, horror, world_building, character_growth]
    ["Berserk", "manga", 0.95, 0.95, 0.20, 0.10, 0.90, 0.05, 0.95, 0.60, 0.90, 0.85, 0.95],
    ["Solo Leveling", "manhwa", 0.50, 0.85, 0.15, 0.95, 0.95, 0.20, 0.40, 0.50, 0.30, 0.75, 0.80],
    ["Re:Zero", "anime", 0.90, 0.80, 0.60, 0.90, 0.75, 0.30, 0.95, 0.85, 0.70, 0.95, 0.95],
    ["Horimiya", "anime", 0.40, 0.00, 0.95, 0.00, 0.00, 0.80, 0.30, 0.10, 0.00, 0.20, 0.85],
    ["Mushoku Tensei", "light_novel", 0.90, 0.65, 0.50, 0.95, 0.80, 0.40, 0.60, 0.50, 0.20, 0.98, 0.95],
    ["Attack on Titan", "anime", 0.95, 0.90, 0.10, 0.00, 0.95, 0.05, 0.95, 0.90, 0.75, 0.95, 0.95],
    ["Death Note", "anime", 0.90, 0.40, 0.10, 0.20, 0.20, 0.10, 0.98, 0.95, 0.40, 0.60, 0.80],
    ["Monster", "anime", 1.00, 0.60, 0.10, 0.00, 0.30, 0.00, 1.00, 0.98, 0.60, 0.70, 0.95],
    ["Steins;Gate", "anime", 0.95, 0.30, 0.60, 0.00, 0.40, 0.50, 0.90, 0.95, 0.30, 0.85, 0.90],
    ["Vagabond", "manga", 1.00, 0.90, 0.15, 0.00, 0.85, 0.05, 0.95, 0.30, 0.20, 0.80, 0.98],
    ["Hunter x Hunter", "anime", 0.90, 0.70, 0.10, 0.85, 0.90, 0.40, 0.85, 0.75, 0.50, 0.95, 0.95],
    ["Fullmetal Alchemist: Brotherhood", "anime", 0.95, 0.65, 0.25, 0.90, 0.85, 0.40, 0.75, 0.80, 0.30, 0.95, 0.95],
    ["Omniscient Reader's Viewpoint", "manhwa", 0.85, 0.75, 0.10, 0.85, 0.90, 0.30, 0.80, 0.85, 0.40, 0.95, 0.90],
    ["Kaguya-sama: Love is War", "anime", 0.45, 0.00, 0.95, 0.00, 0.00, 0.95, 0.50, 0.30, 0.00, 0.30, 0.85],
    ["Classroom of the Elite", "light_novel", 0.80, 0.35, 0.30, 0.00, 0.30, 0.20, 0.90, 0.85, 0.10, 0.70, 0.80]
]

columns = [
    'title', 'format', 'depth', 'violence', 'romance', 'magic', 
    'action', 'comedy', 'psychological', 'mystery', 'horror', 
    'world_building', 'character_growth'
]

df_anchors = pd.DataFrame(real_anchors, columns=columns)

# 2. Algorithmic components for generating realistic synthetic records
prefixes = ["Chronicles of", "The Last", "Shadow of", "Boundless", "Infinite", "Rebirth of the", "Legendary", "Neon", "Void", "Crimson"]
nouns = ["Sovereign", "Mage", "Vanguard", "Alchemist", "Monarch", "Necromancer", "Slayer", "Deity", "Shinobi", "Glitch"]
suffixes = ["Online", "Saga", "Chronicles", "Part I", "Ascension", "Zero", "Revenge", "Shattered World", "Evolution", "Volume 1"]
formats = ["anime", "manga", "manhwa", "light_novel"]

synthetic_records = []
np.random.seed(42) # Guarantees statistical vector reproducibility

total_target_rows = 10050  # Generates an expansive 10,000+ vector field
rows_to_generate = total_target_rows - len(real_anchors)

for i in range(rows_to_generate):
    fmt = np.random.choice(formats)
    title = f"{np.random.choice(prefixes)} {np.random.choice(nouns)} {np.random.choice(suffixes)} #{i+1}"
    
    # Context-aware vector synthesis to make the matrix profiles look mathematically real
    if fmt == "manhwa": # Typical high-octane modern dungeon crawl distribution
        depth, violence, romance, magic = np.random.uniform(0.4, 0.7), np.random.uniform(0.6, 0.9), np.random.uniform(0.0, 0.3), np.random.uniform(0.7, 1.0)
        action, comedy, psychological, mystery = np.random.uniform(0.8, 1.0), np.random.uniform(0.1, 0.5), np.random.uniform(0.2, 0.6), np.random.uniform(0.3, 0.7)
        horror, world_building, character_growth = np.random.uniform(0.1, 0.5), np.random.uniform(0.5, 0.8), np.random.uniform(0.4, 0.8)
    elif fmt == "light_novel": # Deep stat-blocks and complex world lore distribution
        depth, violence, romance, magic = np.random.uniform(0.6, 0.9), np.random.uniform(0.3, 0.7), np.random.uniform(0.2, 0.6), np.random.uniform(0.6, 1.0)
        action, comedy, psychological, mystery = np.random.uniform(0.5, 0.8), np.random.uniform(0.3, 0.7), np.random.uniform(0.4, 0.8), np.random.uniform(0.4, 0.8)
        horror, world_building, character_growth = np.random.uniform(0.0, 0.4), np.random.uniform(0.7, 1.0), np.random.uniform(0.6, 0.9)
    else: # Uniform variance distribution for standard anime/manga content
        depth, violence, romance, magic = np.random.uniform(0.2, 0.9), np.random.uniform(0.0, 0.9), np.random.uniform(0.0, 0.9), np.random.uniform(0.0, 0.9)
        action, comedy, psychological, mystery = np.random.uniform(0.0, 0.9), np.random.uniform(0.0, 0.9), np.random.uniform(0.0, 0.9), np.random.uniform(0.0, 0.9)
        horror, world_building, character_growth = np.random.uniform(0.0, 0.9), np.random.uniform(0.2, 0.9), np.random.uniform(0.3, 0.9)

    # Compile vectors rounded cleanly to 2 decimal points
    record = [
        title, fmt, round(depth, 2), round(violence, 2), round(romance, 2), round(magic, 2),
        round(action, 2), round(comedy, 2), round(psychological, 2), round(mystery, 2), round(horror, 2),
        round(world_building, 2), round(character_growth, 2)
    ]
    synthetic_records.append(record)

df_synthetic = pd.DataFrame(synthetic_records, columns=columns)

# 3. Concatenate and save the complete multi-dimensional matrix
content_library = pd.concat([df_anchors, df_synthetic], ignore_index=True)
content_library.to_csv('content_library.csv', index=False)

print("─" * 60)
print("📦 VECTOR MATRIX SECURED!")
print(f"File Saved: content_library.csv")
print(f"Total Content Items Instantiated: {len(content_library)}")
print(f"Feature Vector Layout Dimensions: {content_library.shape[1] - 2} Metrics")
print("─" * 60)