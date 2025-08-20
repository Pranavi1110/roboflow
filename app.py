import cv2
import os
from inference_sdk import InferenceHTTPClient

# Initialize client
CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="k2V3bNEH3WN48VR4TF1Y"
)

# Input and output paths
input_image = "images/pot-2.jpg"
output_dir = "results"
os.makedirs(output_dir, exist_ok=True)

# Run inference
result = CLIENT.infer(input_image, model_id="pothole-detection-bqu6s-dwjbo/1")

# Load the original image
image = cv2.imread(input_image)

# Draw bounding boxes
for pred in result['predictions']:
    x, y, w, h = int(pred['x']), int(pred['y']), int(pred['width']), int(pred['height'])
    confidence = pred['confidence']
    label = pred['class']

    # Convert (x,y,w,h) center format to (x1,y1,x2,y2)
    x1 = int(x - w / 2)
    y1 = int(y - h / 2)
    x2 = int(x + w / 2)
    y2 = int(y + h / 2)

    # Draw rectangle
    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # Add label + confidence
    text = f"{label}: {confidence:.2f}"
    cv2.putText(image, text, (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

# Save result
output_path = os.path.join(output_dir, "detected.jpg")
cv2.imwrite(output_path, image)

print(f"✅ Detection saved at {output_path}")
