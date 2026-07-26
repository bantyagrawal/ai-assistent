# AI Interview Assistant

A portable, obfuscated AI Interview Assistant with a custom UI layout and screen capture protection.

## Features
- **Modern UI**: Clean and minimal interface built with Streamlit and PyWebView.
- **Privacy & Security**: Built-in screen capture protection (`SetWindowDisplayAffinity`) to exclude the window from screenshots, screen shares, and recordings.
- **Portability**: Runs out-of-the-box on Windows machines using an embedded Python environment without requiring a system-wide Python installation.

---

## How to Run (Development Mode)

If you have Python installed locally, you can run the assistant from source:

1. Clone or extract this directory.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Run the application launcher:
   ```bash
   python launcher.py
   ```

---

## How to Build the Portable Version

To generate a standalone folder that you can share with others:

1. Double-click `build_release.bat` or run:
   ```bash
   python build_portable.py
   ```
2. This creates the portable package in the `dist/AI_Assistant` folder.

---

## Sharing and Running the Portable Version (Troubleshooting)

When you compress the portable `AI_Assistant` folder into a `.zip` file and send it to someone via the internet (e.g., Discord, Slack, email, Google Drive), Windows tags it with the **Mark of the Web (MotW)**. 

Because the portable folder contains custom `.bat` scripts and an unsigned embedded `python.exe` binary, **Windows Smart App Control** or **SmartScreen** will block it with the following error:
> *"Smart App Control blocked a file that may be unsafe"*

### How to Fix / Bypass This:

#### Option 1: Unblock the ZIP file (Recommended)
Before extracting the `.zip` archive, tell Windows that the file is safe:
1. **Right-click** the downloaded `.zip` file and select **Properties**.
2. At the bottom of the **General** tab, check the **Unblock** checkbox.
3. Click **Apply** and then **OK**.
4. Extract the ZIP file and double-click **`Start.bat`** to run the assistant.

#### Option 2: Unblock using PowerShell
If you have already extracted the folder, you can unblock all files inside it at once:
1. Open **PowerShell**.
2. Run the following command (replace with the actual path to the extracted directory):
   ```powershell
   Get-ChildItem -Path "C:\Path\To\AI_Assistant" -Recurse | Unblock-File
   ```
3. Run **`Start.bat`** again.
