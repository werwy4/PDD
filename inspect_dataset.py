import os

# Path to dataset folder
dataset_path = r"C:\Users\swath\Downloads\pdd\dataset"

print("Classes inside dataset:\n")

# Print all folder names
for folder in os.listdir(dataset_path):
    print(folder)

# Count total classes
total_classes = len(os.listdir(dataset_path))

print("\nTotal Classes:", total_classes)