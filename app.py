import os
import cv2
import time
from inference_sdk import InferenceHTTPClient

# Initialize Roboflow Client
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="k2V3bNEH3WN48VR4TF1Y"
)

# Input image
image_path = "images/pot-2.jpg"
image = cv2.imread(image_path)

# Run inference
result = CLIENT.infer(image_path, model_id="pothole-detection-bqu6s-dwjbo/1")

# Create results folder if it doesn't exist
os.makedirs("results", exist_ok=True)

# Generate unique filename using timestamp
output_filename = f"results/detected_{int(time.time())}.jpg"

# Draw bounding boxes
for pred in result["predictions"]:
    x, y = int(pred["x"]), int(pred["y"])
    w, h = int(pred["width"]), int(pred["height"])
    confidence = pred["confidence"]
    label = f"{pred['class']} {confidence:.2f}"

    # Calculate top-left and bottom-right
    x1, y1 = x - w // 2, y - h // 2
    x2, y2 = x + w // 2, y + h // 2

    # Draw rectangle
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
    # Put label
    cv2.putText(image, label, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# Save result
cv2.imwrite(output_filename, image)

print(f"✅ Detection saved to {output_filename}")
