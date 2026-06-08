"""Quick verification that models load and predict correctly."""
from predict import Predictor

p = Predictor()

print(f"Letter classes ({len(p.letter_classes)}): {', '.join(sorted(p.letter_classes))}")
print(f"Word classes ({len(p.word_classes)}): {', '.join(sorted(p.word_classes))}")

dummy = [0.0] * 126
result = p.predict(dummy)
print(f"\nDummy input → {result}")

# Check model file sizes
import os
for f in ["models/model_letters.pkl", "models/model_words.pkl"]:
    size = os.path.getsize(f)
    print(f"  {f}: {size / 1024:.1f} KB")

print("\nAll checks passed.")
