#!/usr/bin/env python3
"""
Setup script for Brain Tumor Classification project
"""

import subprocess
import sys
from pathlib import Path

def install_requirements():
    """Install required packages"""
    print("📦 Installing requirements...")
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-r", "requirements.txt"])
    print("✅ Requirements installed successfully!")

def create_directories():
    """Create necessary directories"""
    print("📁 Creating directories...")
    directories = ["data", "models", "outputs", "tests"]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"✅ Created {directory}/ directory")

def run_demo():
    """Run the demo script"""
    print("🚀 Running demo...")
    subprocess.check_call([sys.executable, "demo.py"])

def main():
    """Main setup function"""
    print("🧠 Brain Tumor Classification Setup")
    print("=" * 50)
    
    try:
        create_directories()
        install_requirements()
        run_demo()
        
        print("\n🎉 Setup completed successfully!")
        print("\nNext steps:")
        print("1. Place your brain MRI dataset in the 'data/' directory")
        print("2. Run: python train.py --data_dir data --model all")
        print("3. Run: streamlit run streamlit_app.py")
        
    except Exception as e:
        print(f"❌ Setup failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
