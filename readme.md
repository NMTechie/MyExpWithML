# Some General Links
- https://rapidapi.com/ for free API for data 

# Little about pythons 
💡To install anything with winget please use "--scope machine" with **_admin context_**. This will make the installtion machine wide and easy to manage from installation and uninstalltion perspective.
```powershell
winget install --id Python.Pyton.3.15 --scope machine
```
✅ Once you install through **winget** , you see that new version actually showing when you run below command in pwsh 
```powershell
pyhton --version
```
✅ even control panel will show only the latest one. The **_The thing is both installation is there. You just need make them pick correctly_**
```powershell
py -0p # shows all the available installed python version
py -3.12 # Set the context with python 3.12
py -3.15 # Set the context with python 3.15
```
🔴 **__The Trick Part -> Set Python 3.12 as the default for the `python` command__**

Windows picks whichever `python.exe` appears first in your `PATH` environment variable. When 3.15 was installed, its paths were inserted ahead of 3.12.

1.  **Open the Environment Variables GUI** using the command from earlier:
    ```powershell
    rundll32 sysdm.cpl,EditEnvironmentVariables
    ```
2.  Under **User variables** (or **System variables** if installed system-wide), select **`Path`** and click **Edit**.
3.  Find the two entries for Python 3.12 (typically ending in `\Python312\` and `\Python312\Scripts\`).
4.  Select each 3.12 entry and click **Move Up** until both sit **above** the `\Python315\` and `\Python315\Scripts\` entries.
5.  Click **OK** on all windows to save.

🔴 **_Another Important diff to understand python and py command in pwsh_**
The core difference is that `python command` runs a single interpreter directly via your PATH, whereas `py command` is the Windows Python Launcher—a wrapper utility that locates and routes commands to any installed Python version.


💡To upgrade python version from winget, please check which are the version(s) that are available
```powershell
# List all Python installations
winget list --name Python
```
#### *Virtual Environments*
This required by doing this in mind of MLDLC or MLOPS. It provides neat segregation of your environemnt installtion needs.
>
- First run `python -m venv PutYourEnvName` **_rather use_** 
```powershell 
py -3.12 -m venv .venv312 # Create a virtual environment using Python 3.12
py -3.15 -m venv .venv315 # Create a virtual environment using Python 3.15
```
- then go inside PutYourEnvName\scripts\ and run activate.ps1

#### *Select the Interpreter of your venv*
- After activating the venv , pres cntrl+shift+P to open the command pallet 
- Choose your venv\scripts\python.exe as the interpreter
- This instruct which python interpreter you want to use through your venv for compiling and run python.

#### *How to run jupyter notebook from virtual environment in side VS Code*
Running a Jupyter Notebook from a virtual environment in VS Code is straightforward — you just need to ensure that:
>
- The virtual environment has Jupyter installed.(pip install jupyter --> after activating the virtual environment)
- VS Code is configured to use the correct Python interpreter (your venv). --> (Select kernel from jupyter notebook)
- The Jupyter extension for VS Code is installed. 