"""Database initialization script"""

import os
import numpy as np
import json

def initialize_database():
    """Initialize empty database structure"""
    
    # Create directories
    os.makedirs('face_data/photos', exist_ok=True)
    
    # Initialize empty embeddings database
    db = {}
    np.save('face_data/db.npy', db)
    print("✓ Created face_data/db.npy")
    
    # Initialize empty enrolled users
    enrolled = {}
    with open('face_data/enrolled_data.json', 'w') as f:
        json.dump(enrolled, f, indent=2)
    print("✓ Created face_data/enrolled_data.json")
    
    # Initialize attendance log
    with open('face_data/attendance_log.csv', 'w') as f:
        f.write('name,timestamp,confidence,photo\n')
    print("✓ Created face_data/attendance_log.csv")
    
    print("\nDatabase initialized successfully!")
    print("Run 'python app.py' to start the application")

if __name__ == '__main__':
    initialize_database()
