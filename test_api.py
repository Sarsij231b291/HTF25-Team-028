"""
Test script for the Asteroid Classification API
"""

import requests
import json
import time

def test_api():
    """Test the API endpoints"""
    base_url = "http://localhost:5000"
    
    print("🧪 Testing Asteroid Classification API")
    print("=" * 50)
    
    # Test 1: Health check
    print("\n1. Testing health endpoint...")
    try:
        response = requests.get(f"{base_url}/api/health", timeout=5)
        if response.status_code == 200:
            health_data = response.json()
            print(f"✅ Health check passed: {health_data}")
        else:
            print(f"❌ Health check failed: {response.status_code}")
            return False
    except Exception as e:
        print(f"❌ Health check error: {e}")
        return False
    
    # Test 2: Features endpoint
    print("\n2. Testing features endpoint...")
    try:
        response = requests.get(f"{base_url}/api/features", timeout=5)
        if response.status_code == 200:
            features_data = response.json()
            print(f"✅ Features endpoint working: {len(features_data.get('features', []))} features")
        else:
            print(f"❌ Features endpoint failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Features endpoint error: {e}")
    
    # Test 3: Prediction endpoint
    print("\n3. Testing prediction endpoint...")
    
    # Sample asteroid data
    test_data = {
        "Relative Velocity km per hr": 25000,
        "Miss Dist.(Astronomical)": 0.05,
        "Semi Major Axis": 1.5,
        "Orbital Period": 500,
        "approach_year": 2025,
        "approach_month": 6,
        "Jupiter Tisserand Invariant": 3.5,
        "Orbit Uncertainity": 2,
        # Add default values for other required features
        "Epoch Date Close Approach": 1000000000000,
        "Relative Velocity km per sec": 25000 / 3600,
        "Miles per hour": 25000 * 0.621371,
        "Miss Dist.(lunar)": 0.05 * 384.4,
        "Miss Dist.(kilometers)": 0.05 * 149597870.7,
        "Miss Dist.(miles)": 0.05 * 92955807.3,
        "Epoch Osculation": 2458000.5,
        "Asc Node Longitude": 180,
        "Perihelion Arg": 180,
        "Aphelion Dist": 1.5 * 2,
        "Perihelion Time": 2458000.5,
        "Mean Anomaly": 180,
        "Mean Motion": 360 / 500,
        "approach_day": 15,
        "log_miss_distance": 0.05,  # log1p(0.05)
        "log_velocity": 25000,  # log1p(25000)
        "log_semi_major": 1.5  # log1p(1.5)
    }
    
    try:
        response = requests.post(
            f"{base_url}/api/predict",
            json=test_data,
            headers={"Content-Type": "application/json"},
            timeout=10
        )
        
        if response.status_code == 200:
            prediction_data = response.json()
            print("✅ Prediction successful!")
            print(f"   Prediction: {prediction_data.get('prediction_text', 'Unknown')}")
            print(f"   Confidence: {prediction_data.get('confidence', 0)}%")
            print(f"   Hazardous Probability: {prediction_data.get('hazardous_probability', 0)}%")
            print(f"   Non-Hazardous Probability: {prediction_data.get('non_hazardous_probability', 0)}%")
        else:
            print(f"❌ Prediction failed: {response.status_code}")
            print(f"   Response: {response.text}")
            return False
            
    except Exception as e:
        print(f"❌ Prediction error: {e}")
        return False
    
    # Test 4: Web interface
    print("\n4. Testing web interface...")
    try:
        response = requests.get(f"{base_url}/", timeout=5)
        if response.status_code == 200:
            print("✅ Web interface accessible")
            print(f"   Content length: {len(response.text)} characters")
        else:
            print(f"❌ Web interface failed: {response.status_code}")
    except Exception as e:
        print(f"❌ Web interface error: {e}")
    
    print("\n" + "=" * 50)
    print("🎉 API testing completed!")
    print(f"🌐 Web interface: {base_url}")
    print("📱 Open the URL in your browser to use the web interface")
    
    return True

if __name__ == "__main__":
    # Wait a moment for the server to start
    print("⏳ Waiting for server to start...")
    time.sleep(2)
    
    test_api()
