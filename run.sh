#!/bin/bash

# Face Attendance System Startup Script

echo "Starting Face Attendance System..."
echo ""

# Check if Python is installed
if ! command -v python3 &> /dev/null; then
    echo "Error: Python 3 is not installed"
    exit 1
fi

# Check if requirements are installed
if ! python3 -c "import flask, mediapipe, cv2" 2>/dev/null; then
    echo "Installing dependencies..."
    pip install -r requirements.txt
fi

# Create necessary directories
mkdir -p face_data/photos

# Start the application
echo "Application starting at http://localhost:5000"
echo "Admin dashboard at http://localhost:5000/admin"
echo ""
python3 app.py
