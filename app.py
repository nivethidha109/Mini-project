from flask import Flask, render_template, request, jsonify
import torch
import torch.nn as nn
from torchvision import transforms, models
from PIL import Image
import io

app = Flask(__name__)

# Setup device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Define model architecture (same as training)
class PhishingDetector(nn.Module):
    def __init__(self):
        super(PhishingDetector, self).__init__()
        self.model = models.resnet18(pretrained=False)
        self.model.fc = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(self.model.fc.in_features, 128),
            nn.ReLU(),
            nn.Linear(128, 2)
        )
    
    def forward(self, x):
        return self.model(x)

# Load trained model
print("Loading AI model...")
model = PhishingDetector().to(device)

try:
    model.load_state_dict(torch.load('models/saved_models/phishing_detector.pth', 
                                     map_location=device))
    model.eval()
    print("✓ Model loaded successfully!")
except Exception as e:
    print(f"✗ Error loading model: {e}")
    print("Make sure phishing_detector.pth exists in models/saved_models/")

# Image preprocessing
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

def analyze_image(image_file):
    """Analyze uploaded screenshot"""
    try:
        # Read and process image
        image = Image.open(io.BytesIO(image_file.read())).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Get prediction
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = torch.softmax(outputs, dim=1)
            confidence, predicted = torch.max(probabilities, 1)
            
            is_phishing = predicted.item() == 1
            confidence_score = confidence.item() * 100
            phishing_prob = probabilities[0][1].item() * 100
            legitimate_prob = probabilities[0][0].item() * 100
        
        # Calculate risk score
        risk_score = phishing_prob
        
        # Determine risk level and color
        if risk_score < 30:
            risk_level = "Low"
            risk_color = "#00ff88"
        elif risk_score < 60:
            risk_level = "Medium"
            risk_color = "#f59e0b"
        else:
            risk_level = "High"
            risk_color = "#ff5252"
        
        return {
            'is_phishing': is_phishing,
            'confidence': round(confidence_score, 2),
            'phishing_probability': round(phishing_prob, 2),
            'legitimate_probability': round(legitimate_prob, 2),
            'risk_score': round(risk_score, 2),
            'risk_level': risk_level,
            'risk_color': risk_color,
            'verdict': 'Phishing Website' if is_phishing else 'Legitimate Website'
        }
    
    except Exception as e:
        return {'error': str(e)}

@app.route('/')
def home():
    """Main page"""
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    """Analyze uploaded screenshot"""
    if 'screenshot' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['screenshot']
    
    if file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    
    # Analyze
    result = analyze_image(file)
    
    if 'error' in result:
        return jsonify(result), 500
    
    return jsonify(result)

if __name__ == '__main__':
    print("\n" + "="*60)
    print("🛡️  PHISHING DETECTOR - CYBER DEFENSE WEB APP")
    print("="*60)
    print("\n✓ Server starting...")
    print("✓ Open browser: http://localhost:5000")
    print("\nPress Ctrl+C to stop\n")
    app.run(debug=True, host='0.0.0.0', port=5000)