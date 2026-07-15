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


    return subprocess.Popen(

        [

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






# ---------------------------------
# Main
# ---------------------------------

if __name__ == "__main__":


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



    streamlit_process.kill()



    print(
        "Application closed"
    )