import os
import sys
import time
import subprocess
import urllib.request
import webbrowser

# starts mlflow, trains the model (only first time), then api and streamlit
# stop everything with ctrl+c

os.chdir(os.path.dirname(os.path.abspath(__file__)))

# use the venv of this project, even if another venv is activated
if os.path.exists("venv/bin/python"):
    python = "venv/bin/python"
else:
    python = sys.executable

first_time = not os.path.exists("mlflow_data/mlflow.db")
os.makedirs("mlflow_data", exist_ok=True)

processes = []

print("starting mlflow...")
processes.append(subprocess.Popen([
    python, "-m", "mlflow", "server", "--host", "127.0.0.1", "--port", "5050",
    "--backend-store-uri", "sqlite:///mlflow_data/mlflow.db",
    "--artifacts-destination", "mlflow_data/artifacts",
]))

# wait until mlflow answers
while True:
    try:
        urllib.request.urlopen("http://127.0.0.1:5050/health")
        break
    except Exception:
        if processes[0].poll() is not None:
            print("mlflow did not start. install the libraries first:")
            print("    python3 -m venv venv")
            print("    venv/bin/pip install -r requirements.txt")
            sys.exit(1)
        time.sleep(1)

if first_time:
    print("first run, training the model...")
    subprocess.run([python, "train.py"])

print("starting api...")
processes.append(subprocess.Popen([python, "-m", "uvicorn", "main:app", "--port", "8000"]))

print("starting streamlit...")
# headless so it doesnt ask for email on first start
processes.append(subprocess.Popen([python, "-m", "streamlit", "run", "app.py", "--server.headless", "true"]))

time.sleep(5)
webbrowser.open("http://localhost:8501")

print("\nMLflow:    http://127.0.0.1:5050")
print("API docs:  http://127.0.0.1:8000/docs")
print("Streamlit: http://localhost:8501")
print("press ctrl+c to stop\n")

try:
    while True:
        time.sleep(1)
except KeyboardInterrupt:
    print("\nstopping...")
    for p in processes:
        p.terminate()
    for p in processes:
        p.wait()
    print("stopped")
