# 🛰️ Asteroid Hazard Classification System

A machine learning-powered web application that predicts whether asteroids pose a hazard to Earth based on their orbital and physical characteristics.

## 🌟 Features

- **Machine Learning Model**: Random Forest classifier trained on asteroid data
- **Web Interface**: User-friendly HTML interface for inputting asteroid parameters
- **Real-time Prediction**: Instant hazard level predictions with confidence scores
- **RESTful API**: Flask backend with JSON API endpoints
- **Responsive Design**: Works on desktop and mobile devices

## 🚀 Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Train the Model
```bash
python train_model.py
```
This will create the necessary model files:
- `asteroid_model.pkl` - Trained Random Forest model
- `asteroid_scaler.pkl` - Feature scaler
- `asteroid_features.pkl` - Feature names

### 3. Start the Web Application
```bash
python run_app.py
```
Or directly:
```bash
python app.py
```

### 4. Open in Browser
Navigate to: http://localhost:5000

## 📊 Model Performance

- **Accuracy**: 83.57%
- **Algorithm**: Random Forest Classifier
- **Features**: 25 orbital and physical parameters
- **Training Data**: 4,534 asteroid observations

## 🔧 API Endpoints

### POST /api/predict
Predict asteroid hazard level
```json
{
  "Relative Velocity km per hr": 25000,
  "Miss Dist.(Astronomical)": 0.05,
  "Semi Major Axis": 1.5,
  "Orbital Period": 500,
  "approach_year": 2025,
  "approach_month": 6,
  "Jupiter Tisserand Invariant": 3.5,
  "Orbit Uncertainity": 2
}
```

### GET /api/health
Check API health status

### GET /api/features
Get list of required features and descriptions

## 📁 Project Structure

```
asteroid-classification/
├── dataset/
│   └── dataset.csv          # Training data
├── templates/
│   └── index.html           # Web interface
├── app.py                   # Flask backend
├── train_model.py           # Model training script
├── run_app.py              # Startup script
├── requirements.txt        # Python dependencies
├── README.md              # This file
└── Model files (generated):
    ├── asteroid_model.pkl
    ├── asteroid_scaler.pkl
    └── asteroid_features.pkl
```

## 🎯 Key Features Used for Prediction

1. **Velocity Parameters**
   - Relative velocity (km/hr, km/s, mph)
   - Log-transformed velocity

2. **Distance Parameters**
   - Miss distance (AU, lunar distances, km, miles)
   - Log-transformed miss distance

3. **Orbital Parameters**
   - Semi-major axis
   - Orbital period
   - Jupiter Tisserand invariant
   - Mean anomaly and motion

4. **Approach Information**
   - Approach year, month, day
   - Epoch of close approach

5. **Uncertainty Measures**
   - Orbit uncertainty

## 🔬 Technical Details

- **Framework**: Flask (Python)
- **ML Library**: scikit-learn
- **Frontend**: HTML5, CSS3, JavaScript
- **Data Processing**: pandas, numpy
- **Model Persistence**: joblib

## 🎨 Web Interface Features

- **Input Form**: Easy-to-use form for entering asteroid parameters
- **Sample Data**: Quick-fill button with sample asteroid data
- **Real-time Results**: Instant predictions with visual indicators
- **Confidence Visualization**: Progress bars showing prediction confidence
- **Probability Breakdown**: Detailed probability scores for both classes
- **Responsive Design**: Works on all device sizes

## 🚨 Usage Notes

- The model requires specific input features for accurate predictions
- Default values are automatically filled for optional parameters
- Predictions are based on the training data characteristics
- For production use, consider retraining with more recent data

## 📈 Future Enhancements

- [ ] Add more sophisticated feature engineering
- [ ] Implement model retraining capabilities
- [ ] Add data visualization charts
- [ ] Include asteroid database integration
- [ ] Add batch prediction capabilities
- [ ] Implement user authentication
- [ ] Add prediction history tracking

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📄 License

This project is open source and available under the MIT License.

## 🆘 Support

For issues or questions:
1. Check the API health endpoint: `/api/health`
2. Verify all model files are present
3. Ensure all dependencies are installed
4. Check the console for error messages

---

**Built with ❤️ for planetary defense and space science education**
