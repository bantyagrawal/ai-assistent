import os
import sys
import ctypes

# Change working directory to the directory of the launcher script
os.chdir(os.path.dirname(os.path.abspath(__file__)))

try:
    # Setup DLL search path for pywin32 in embedded environments
    if sys.platform == "win32":
        py_dir = os.path.dirname(sys.executable)
        possible_paths = [
            os.path.join(py_dir, "Lib", "site-packages", "pywin32_system32"),
            os.path.join(py_dir, "lib", "site-packages", "pywin32_system32"),
        ]
        for path in sys.path:
            if "site-packages" in path:
                possible_paths.append(os.path.join(path, "pywin32_system32"))
                possible_paths.append(os.path.join(os.path.dirname(path), "pywin32_system32"))

        for p in possible_paths:
            if os.path.isdir(p):
                try:
                    os.add_dll_directory(p)
                except AttributeError:
                    os.environ["PATH"] = p + os.pathsep + os.environ["PATH"]
                break

    import subprocess
    import time
    import webview
    import win32gui
    import win32con

except Exception as e:
    import traceback
    log_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "launcher_error.log")
    try:
        with open(log_file, "w") as f:
            traceback.print_exc(file=f)
    except Exception:
        pass
    
    try:
        ctypes.windll.user32.MessageBoxW(
            0,
            f"Application failed to initialize.\n\nError: {str(e)}\n\nDetailed logs written to:\n{log_file}",
            "AI Interview Assistant Initialization Error",
            0x10 | 0x0  # MB_ICONERROR | MB_OK
        )
    except Exception:
        pass
    sys.exit(1)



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
        stderr=subprocess.DEVNULL,
        creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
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
            stderr=subprocess.DEVNULL,
            creationflags=subprocess.CREATE_NO_WINDOW if sys.platform == 'win32' else 0
        )
    return None


# -----------------------------
# Main
# -----------------------------
if __name__ == "__main__":
    backend_process = None
    streamlit_process = None
    try:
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

    except Exception as e:
        import traceback
        log_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "launcher_error.log")
        try:
            with open(log_file, "w") as f:
                traceback.print_exc(file=f)
        except Exception:
            pass
        
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(
                0,
                f"Application failed to start.\n\nError: {str(e)}\n\nDetailed logs written to:\n{log_file}",
                "AI Interview Assistant Startup Error",
                0x10 | 0x0 # MB_ICONERROR | MB_OK
            )
        except Exception:
            pass
        sys.exit(1)
    finally:
        print("Closing application processes...")
        if streamlit_process:
            try:
                streamlit_process.kill()
            except Exception:
                pass
        if backend_process:
            try:
                backend_process.kill()
            except Exception:
                pass
        print("Application closed")