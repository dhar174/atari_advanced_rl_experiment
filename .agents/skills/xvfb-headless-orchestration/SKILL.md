---
name: xvfb-headless-orchestration
description: Configures Xvfb and PyVirtualDisplay for running GUI applications, rendering RL environments, or visual testing in headless server environments.
risk: low
source: local
source_repo: antigravity-user/skills
source_type: custom
date_added: 2026-09-11
license: MIT
license_source: local
---

# **Virtual Display / Xvfb Headless Orchestration**

> A deterministic process for orchestrating virtual X11 framebuffers to allow visual rendering code to execute successfully on headless servers without physical displays.

## **Overview**

Establish a virtual display environment using Xvfb (X virtual framebuffer) and pyvirtualdisplay. The goal is to safely wrap rendering logic (like Gymnasium env.render(mode='rgb\_array'), Pyglet windows, or browser automation) inside a context manager so it doesn't crash with NoSuchDisplayException on headless systems.

## **When to Use**

* When a script crashes with errors like pyglet.canvas.xlib.NoSuchDisplayException.  
* When encountering \_tkinter.TclError: no display name and no $DISPLAY environment variable.  
* When tasked with recording videos of an RL agent on a cloud VM or CI/CD pipeline.  
* When generating visual plots or diagrams that rely on a GUI backend (e.g., specific matplotlib backends).

**When NOT to use:**

* When executing code on a local developer machine where the user explicitly wants to watch the window render on their physical monitor.  
* When the rendering can be done natively via headless software renderers (e.g., EGL for MuJoCo) that do not require X11.

## **The Core Process**

### **Step 1: System-Level Dependencies**

* pyvirtualdisplay is a Python wrapper. It **requires** the xvfb binary to be installed on the host OS.  
* If the xvfb binary is missing, you MUST halt execution. Do not attempt to bypass this with Python code. Output the exact command (sudo apt-get install xvfb for Debian/Ubuntu) and instruct the user to run it, or add it to their Dockerfile.

### **Step 2: The Context Manager**

* Always instantiate the virtual display using a context manager (with Display(...) as disp:). This guarantees that the Xvfb process is correctly terminated when the block exits, preventing severe memory leaks and zombie processes.  
* Set visible=0 (or False) and provide a standard resolution (e.g., size=(1400, 900)).  
* Import path: from pyvirtualdisplay import Display.

### **Step 3: Scoping the Execution**

* Do not wrap the entire Python script. Wrap only the specific logic that requires a display (e.g., the evaluation loop where env.render() is called). Wrapping non-visual code (like data loading or network training) wastes memory and can mask unrelated standard output errors.  
* Example:  
  from pyvirtualdisplay import Display

  with Display(visible=0, size=(1400, 900)):  
      \# GUI or rendering logic goes here  
      obs \= env.reset()  
      img \= env.render()

### **Step 4: Environment Variable Verification**

* Under the hood, pyvirtualdisplay sets the $DISPLAY environment variable for the duration of the context block. If you spawn a subprocess within this block, you MUST explicitly pass the environment using env=os.environ.copy() (e.g., subprocess.run(\['python', 'script.py'\], env=os.environ.copy())).

## **Red Flags**

* **Orphaned Processes:** Starting a display via display \= Display().start() and forgetting to call display.stop(). Always use the with statement instead.  
* **Missing OS Dependencies:** Adding PyVirtualDisplay to requirements.txt but forgetting to check for the system-level xvfb package.  
* **Hardware Acceleration:** Assuming Xvfb supports full GPU hardware acceleration. It relies heavily on software rendering (e.g., llvmpipe). Be aware of performance overhead for 3D intensive tasks.

## **Verification**

After generating headless rendering code, ensure:

* \[ \] from pyvirtualdisplay import Display is imported.  
* \[ \] The display is instantiated using a with context block.  
* \[ \] The bundled verify\_headless.py script has been executed to confirm xvfb is actually available on the host OS and the display hooks correctly.

## **Limitations**

* This skill handles 2D and basic 3D software rendering via X11. For advanced GPU-accelerated headless rendering (like rendering MuJoCo or Isaac Gym natively on a GPU), EGL or OSMesa setup is required instead.