import cv2
import numpy as np
import os

# 1. USE THE FULL ABSOLUTE PATH
# Note: the 'r' at the start is very important for Windows paths!
img_path = r"C:\Users\hp\Desktop\computer vision\task 1\sample.jpg"

# 2. Check if the file actually exists before doing anything
if not os.path.exists(img_path):
    print(f"ERROR: The file was not found at: {img_path}")
    print("Please check if the folder name is 'task 1' (with a space) or 'task1'.")
else:
    # 3. Load the image
    image = cv2.imread(img_path)

    if image is None:
        print("ERROR: Failed to load image. The file might be corrupted or not a real image.")
    else:
        # 4. Process the image
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        resized_img = cv2.resize(gray, (64, 128))

        # 5. Compute HOG
        hog = cv2.HOGDescriptor()
        features = hog.compute(resized_img)

        print("--- SUCCESS ---")
        print(f"HOG feature vector shape: {features.shape}")
        print("First 5 values:")
        print(features[:5])