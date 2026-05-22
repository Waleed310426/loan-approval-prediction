import webview
import threading
import uvicorn
import time
import os
import sys
import socket

# ─── Fix paths when running as frozen EXE ───────────────────────
if getattr(sys, 'frozen', False):
    # Add the _MEIPASS temp dir to sys.path so 'api' package is found
    sys.path.insert(0, sys._MEIPASS)

from api.main import app

def is_port_open(host, port, timeout=0.5):
    """Check if a TCP port is accepting connections."""
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False

def run_server():
    """Start the FastAPI server."""
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="error")

if __name__ == "__main__":
    # Start FastAPI server in background thread
    t = threading.Thread(target=run_server, daemon=True)
    t.start()

    # Wait until server is actually ready (up to 15 seconds)
    print("Starting server...")
    for i in range(30):
        if is_port_open("127.0.0.1", 8000):
            print(f"Server ready after {(i+1)*0.5:.1f}s")
            break
        time.sleep(0.5)
    else:
        print("Warning: server did not respond in time, opening anyway...")

    # Create native desktop window
    window = webview.create_window(
        title="نظام التنبؤ بموافقة القروض - وليد العنسي",
        url="http://127.0.0.1:8000",
        width=1280,
        height=820,
        resizable=True,
        min_size=(900, 600)
    )

    webview.start()
