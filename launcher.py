import subprocess
import time
import ctypes
import webview

import win32gui
import win32con



PORT = 8501



# ---------------------------------
# Windows Display Affinity
# ---------------------------------

WDA_EXCLUDEFROMCAPTURE = 0x11



# ---------------------------------
# PyWebView API
# ---------------------------------

class WindowAPI:


    def close_app(self):

        print(
            "Closing application..."
        )


        webview.windows[0].destroy()




# ---------------------------------
# Start Streamlit
# ---------------------------------

def start_streamlit():
    import sys
    return subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            "app.py",
            "--server.port",
            str(PORT),
            "--server.headless",
            "true"
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL
    )





# ---------------------------------
# Hide Taskbar + Alt Tab
# ---------------------------------

def hide_from_taskbar(hwnd):


    style = win32gui.GetWindowLong(

        hwnd,

        win32con.GWL_EXSTYLE

    )


    style |= win32con.WS_EX_TOOLWINDOW


    style &= ~win32con.WS_EX_APPWINDOW



    win32gui.SetWindowLong(

        hwnd,

        win32con.GWL_EXSTYLE,

        style

    )



    win32gui.SetWindowPos(

        hwnd,

        0,

        0,

        0,

        0,

        0,

        win32con.SWP_NOMOVE

        |

        win32con.SWP_NOSIZE

        |

        win32con.SWP_NOZORDER

        |

        win32con.SWP_FRAMECHANGED

    )





# ---------------------------------
# Screen Capture Protection
# ---------------------------------

def protect_window(hwnd):


    result = ctypes.windll.user32.SetWindowDisplayAffinity(

        hwnd,

        WDA_EXCLUDEFROMCAPTURE

    )



    if result:

        print(
            "Display protection enabled"
        )

    else:

        print(
            "Display protection failed"
        )





# ---------------------------------
# Setup Window
# ---------------------------------

def setup_window():


    hwnd = None



    for i in range(20):


        hwnd = win32gui.FindWindow(

            None,

            "AI Interview Assistant"

        )


        if hwnd:

            break


        time.sleep(1)



    if hwnd:


        print(
            "Window Handle:",
            hwnd
        )


        # Hide from screen capture

        protect_window(hwnd)



        # Hide taskbar icon

        hide_from_taskbar(hwnd)



    else:


        print(
            "Window not found"
        )





# -----------------------------
# Start Backend
# -----------------------------
def start_backend():
    import sys
    import os
    if os.path.exists("backend_api.py"):
        return subprocess.Popen(
            [sys.executable, "backend_api.py"],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL
        )
    return None


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    backend_process = None
    
    # Read .env to see if BACKEND_URL is local
    start_local_backend = True
    try:
        if os.path.exists(".env"):
            with open(".env", "r") as f:
                for line in f:
                    if line.strip().startswith("BACKEND_URL="):
                        val = line.split("=", 1)[1].strip()
                        if "localhost" not in val and "127.0.0.1" not in val:
                            start_local_backend = False
    except Exception:
        pass

    if start_local_backend:
        print("Starting local backend API server...")
        backend_process = start_backend()

    print("Starting Streamlit frontend...")
    streamlit_process = start_streamlit()

    time.sleep(5)

    api = WindowAPI()

    window = webview.create_window(
        title="AI Interview Assistant",
        url=f"http://localhost:{PORT}",
        width=500,
        height=700,
        resizable=True,
        frameless=True,
        on_top=True,
        js_api=api
    )

    window.events.loaded += setup_window

    webview.start()

    print("Closing application processes...")
    streamlit_process.kill()
    if backend_process:
        backend_process.kill()

    print("Application closed")