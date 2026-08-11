import os
import sys
import subprocess

def run_streamlit():
    """Run the Streamlit application."""
    # Ensure we point to the correct UI entry point
    app_path = os.path.join(os.path.dirname(__file__), "src", "app", "ui.py")
    
    # Use subprocess to run Streamlit
    try:
        subprocess.run([sys.executable, "-m", "streamlit", "run", app_path], check=True)
    except KeyboardInterrupt:
        print("\nApplication stopped.")
    except Exception as e:
        print(f"Error starting application: {e}")

if __name__ == "__main__":
    run_streamlit()
