import sys
import joblib
from feature_extraction import load_image, extract, CLASSES, USE_LBP

if len(sys.argv) < 2:
    print("Usage: python predict.py <image_path>")
    sys.exit(1)

model = joblib.load("svm_model.joblib")
img = load_image(sys.argv[1])
feats = extract(img, use_lbp=USE_LBP).reshape(1, -1)   
pred = model.predict(feats)[0]
score = model.decision_function(feats)[0]
print(f"Predicted: {CLASSES[pred]}  (decision score {score:.2f})")