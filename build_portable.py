import os
import sys
import platform
import urllib.request
import zipfile
import shutil
import subprocess

def get_python_version():
    return platform.python_version()

def download_file(url, dest):
    print(f"Downloading {url}...")
    urllib.request.urlretrieve(url, dest)
    print("Download completed.")

def setup_portable_env():
    # 1. Create build directories
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    dist_dir = os.path.join(workspace_dir, "dist")
    app_release_dir = os.path.join(dist_dir, "AI_Assistant")
    python_env_dir = os.path.join(app_release_dir, "py")
    temp_dir = os.path.join(dist_dir, "temp")
    
    # Clean up previous builds to avoid conflicts
    if os.path.exists(app_release_dir):
        print("Cleaning up previous build directory...")
        shutil.rmtree(app_release_dir)
        
    os.makedirs(app_release_dir, exist_ok=True)
    os.makedirs(python_env_dir, exist_ok=True)
    os.makedirs(temp_dir, exist_ok=True)
    
    # 2. Download Embedded Python
    py_ver = get_python_version()
    embed_zip_url = f"https://www.python.org/ftp/python/{py_ver}/python-{py_ver}-embed-amd64.zip"
    zip_path = os.path.join(temp_dir, "python_embed.zip")
    
    try:
        download_file(embed_zip_url, zip_path)
    except Exception as e:
        print(f"Failed to download embeddable python for version {py_ver}: {e}")
        # Try fallback to standard 3.10.11 or 3.11.9
        fallback_ver = "3.11.9"
        print(f"Trying fallback version {fallback_ver}...")
        embed_zip_url = f"https://www.python.org/ftp/python/{fallback_ver}/python-{fallback_ver}-embed-amd64.zip"
        download_file(embed_zip_url, zip_path)

    # 3. Extract Embedded Python
    print(f"Extracting Python embed package to {python_env_dir}...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(python_env_dir)
        
    # 4. Modify ._pth file to enable site-packages
    print("Modifying ._pth file to enable external library support...")
    pth_file = None
    for file in os.listdir(python_env_dir):
        if file.endswith("._pth"):
            pth_file = os.path.join(python_env_dir, file)
            break
            
    if pth_file:
        with open(pth_file, "r") as f:
            lines = f.readlines()
        
        has_import_site = False
        has_parent_dir = False
        new_lines = []
        for line in lines:
            if line.strip() == "import site":
                has_import_site = True
                new_lines.append(line)
            elif line.strip() == "#import site":
                has_import_site = True
                new_lines.append("import site\n")
            elif line.strip() == "..":
                has_parent_dir = True
                new_lines.append(line)
            else:
                new_lines.append(line)
                
        if not has_parent_dir:
            new_lines.append("..\n")
        if not has_import_site:
            new_lines.append("import site\n")
            
        with open(pth_file, "w") as f:
            f.writelines(new_lines)
        print(f"Updated {pth_file}")
    else:
        print("WARNING: Could not find ._pth file in the embedded python directory!")

    # 5. Download get-pip.py and install pip
    get_pip_url = "https://bootstrap.pypa.io/get-pip.py"
    get_pip_path = os.path.join(temp_dir, "get-pip.py")
    download_file(get_pip_url, get_pip_path)
    
    embedded_python_exe = os.path.join(python_env_dir, "python.exe")
    print("Installing pip inside the embedded environment...")
    subprocess.run([embedded_python_exe, get_pip_path], check=True)
    
    # Install setuptools and wheel to support building packages from source (sdist)
    print("Installing setuptools and wheel build utilities...")
    subprocess.run([embedded_python_exe, "-m", "pip", "install", "setuptools", "wheel"], check=True)
    
    # 6. Install dependencies from requirements.txt
    req_file = os.path.join(workspace_dir, "requirements.txt")
    
    print("Installing dependencies from requirements.txt into the embedded environment...")
    subprocess.run([embedded_python_exe, "-m", "pip", "install", "-r", req_file], check=True)
    
    # 7. Compile application files using py_compile
    print("Compiling source code to bytecode...")
    import py_compile
    
    app_compiled_path = os.path.join(app_release_dir, "app_compiled.pyc")
    backend_compiled_path = os.path.join(app_release_dir, "backend_api_compiled.pyc")
    launcher_compiled_path = os.path.join(app_release_dir, "launcher_compiled.pyc")
    
    py_compile.compile("app.py", app_compiled_path)
    py_compile.compile("backend_api.py", backend_compiled_path)
    py_compile.compile("launcher.py", launcher_compiled_path)
    
    # 8. Create plain-text bootstrappers
    print("Creating plain-text bootstrappers...")
    
    # app.py bootstrapper
    app_wrapper_content = """import marshal
with open("app_compiled.pyc", "rb") as f:
    f.read(16)
    code = marshal.load(f)
exec(code, globals())
"""
    with open(os.path.join(app_release_dir, "app.py"), "w") as f:
        f.write(app_wrapper_content)
        
    # backend_api.py bootstrapper
    backend_wrapper_content = """import marshal
with open("backend_api_compiled.pyc", "rb") as f:
    f.read(16)
    code = marshal.load(f)
exec(code, globals())
"""
    with open(os.path.join(app_release_dir, "backend_api.py"), "w") as f:
        f.write(backend_wrapper_content)
        
    # launcher.py bootstrapper
    launcher_wrapper_content = """import marshal
with open("launcher_compiled.pyc", "rb") as f:
    f.read(16)
    code = marshal.load(f)
exec(code, globals())
"""
    with open(os.path.join(app_release_dir, "launcher.py"), "w") as f:
        f.write(launcher_wrapper_content)
    
    # 9. Copy .env config file and app.ico
    env_src = os.path.join(workspace_dir, ".env")
    if os.path.exists(env_src):
        print("Copying .env to release folder...")
        shutil.copy(env_src, os.path.join(app_release_dir, ".env"))
    else:
        print("Creating .env template in release folder...")
        with open(os.path.join(app_release_dir, ".env"), "w") as f:
            f.write("BACKEND_URL=http://localhost:8000\n")
            
    ico_src = os.path.join(workspace_dir, "app.ico")
    if os.path.exists(ico_src):
        print("Copying app.ico to release folder...")
        shutil.copy(ico_src, os.path.join(app_release_dir, "app.ico"))

    # 10. Create Start.bat launcher
    print("Creating Start.bat launcher...")
    start_bat_path = os.path.join(app_release_dir, "Start.bat")
    with open(start_bat_path, "w") as f:
        f.write("@echo off\n")
        f.write("title AI Interview Assistant Launcher\n")
        f.write("cd /d \"%~dp0\"\n")
        f.write("\n")
        f.write(":: Create or update Desktop Shortcut\n")
        f.write("echo Creating or updating Desktop shortcut...\n")
        f.write("powershell -NoProfile -Command \"")
        f.write("$WshShell = New-Object -ComObject WScript.Shell; ")
        f.write("$DesktopPath = [System.Environment]::GetFolderPath([System.Environment+SpecialFolder]::Desktop); ")
        f.write("if (-not $DesktopPath) { try { $DesktopPath = $WshShell.SpecialFolders.Item('Desktop') } catch {} }; ")
        f.write("if (-not $DesktopPath) { $DesktopPath = $env:USERPROFILE + '\\Desktop' }; ")
        f.write("if (-not (Test-Path $DesktopPath)) { try { New-Item -ItemType Directory -Force -Path $DesktopPath | Out-Null } catch { $DesktopPath = $null } }; ")
        f.write("if ($DesktopPath) { try { ")
        f.write("$Shortcut = $WshShell.CreateShortcut($DesktopPath + '\\AI Interview Assistant.lnk'); ")
        f.write("$Shortcut.TargetPath = '%~dp0py\\pythonw.exe'; ")
        f.write("$Shortcut.Arguments = '\\\"%~dp0launcher.py\\\"'; ")
        f.write("$Shortcut.WorkingDirectory = '%~dp0'; ")
        f.write("$Shortcut.IconLocation = '%~dp0app.ico'; ")
        f.write("$Shortcut.Save() ")
        f.write("} catch {} }\"\n")
        f.write("\n")
        f.write("echo Starting AI Interview Assistant (Obfuscated and Portable)...\n")
        f.write("start \"\" \".\\py\\pythonw.exe\" launcher.py\n")

    # 11. Cleanup temp directory
    print("Cleaning up temporary build files...")
    shutil.rmtree(temp_dir)
    
    # 12. Create ZIP archive of the release folder
    print("Creating ZIP archive of the release folder...")
    zip_output_path = os.path.join(dist_dir, "AI_Assistant")
    if os.path.exists(zip_output_path + ".zip"):
        os.remove(zip_output_path + ".zip")
    shutil.make_archive(zip_output_path, 'zip', dist_dir, "AI_Assistant")
    
    print("\n" + "="*50)
    print("BUILD SUCCESSFUL!")
    print(f"Release directory: {app_release_dir}")
    print(f"Created ZIP package: {zip_output_path}.zip")
    print("="*50)

if __name__ == "__main__":
    setup_portable_env()
