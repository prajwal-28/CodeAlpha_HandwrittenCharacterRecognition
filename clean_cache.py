import os
import shutil
from pathlib import Path

def clean_cache():
    home = Path.home()
    # Common locations for emnist cache
    possible_paths = [
        home / ".cache" / "emnist",
        home / ".keras" / "datasets" / "emnist", # Sometimes here
    ]
    
    found = False
    for path in possible_paths:
        if path.exists():
            print(f"Found cache at: {path}")
            try:
                shutil.rmtree(path)
                print("Cache deleted.")
                found = True
            except Exception as e:
                print(f"Error deleting cache: {e}")
                
    if not found:
        print("No EMNIST cache found in standard locations.")

if __name__ == "__main__":
    clean_cache()
