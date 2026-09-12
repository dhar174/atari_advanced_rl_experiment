import sys
import os
import traceback

def verify_virtual_display():
    """
    Attempts to instantiate a headless virtual display to verify both
    the Python wrapper and the underlying system 'xvfb' dependency.
    """
    print("Verifying Virtual Display orchestration...")
    
    try:
        from pyvirtualdisplay import Display
    except ImportError:
        print("CRITICAL ERROR: 'pyvirtualdisplay' is not installed.")
        print("Run: pip install PyVirtualDisplay")
        sys.exit(1)
        
    try:
        # Attempt to spin up a tiny hidden display
        with Display(visible=0, size=(800, 600)) as disp:
            if "DISPLAY" not in os.environ:
                print("CRITICAL ERROR: 'DISPLAY' environment variable was not set by pyvirtualdisplay.")
                sys.exit(1)
                
            display_port = os.environ["DISPLAY"]
            print(f"SUCCESS: Virtual display successfully started on {display_port}")
            print("System xvfb dependency is present and functional.")
            
        # Verify cleanup
        if "DISPLAY" in os.environ and os.environ["DISPLAY"] == display_port:
             print("WARNING: DISPLAY variable was not cleaned up after context manager exit.")
             
        sys.exit(0)
        
    except FileNotFoundError:
        print("\nCRITICAL ERROR: 'xvfb' binary not found on the system.")
        print("PyVirtualDisplay requires the system-level Xvfb package.")
        print("Fix (Ubuntu/Debian): sudo apt-get update && sudo apt-get install xvfb")
        sys.exit(1)
        
    except Exception as e:
        print("\nCRITICAL ERROR: Failed to start the virtual display.")
        traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    verify_virtual_display()