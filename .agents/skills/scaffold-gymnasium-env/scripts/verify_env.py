import sys
import importlib.util
import inspect
import traceback
import gymnasium as gym
from gymnasium.utils.env_checker import check_env

def verify_environment_file(filepath: str):
    """
    Dynamically loads a Python file, extracts any Gymnasium environments,
    and runs the official Farama check_env validation on them.
    """
    print(f"Loading and verifying: {filepath}...")
    
    # 1. Dynamically load the target python file as a module
    spec = importlib.util.spec_from_file_location("custom_env_module", filepath)
    if spec is None or spec.loader is None:
        print(f"Error: Could not load specification for file {filepath}")
        sys.exit(1)
        
    module = importlib.util.module_from_spec(spec)
    
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to execute module {filepath}.")
        print("This usually means there is a syntax error or import error in the generated code.")
        traceback.print_exc()
        sys.exit(1)

    # 2. Scan the loaded module for classes that inherit from gym.Env
    env_classes = []
    for name, obj in inspect.getmembers(module, inspect.isclass):
        # We want subclasses of gym.Env, but not the base classes themselves
        if issubclass(obj, gym.Env) and obj is not gym.Env and obj is not gym.Wrapper:
            env_classes.append(obj)

    if not env_classes:
        print("ERROR: No classes inheriting from 'gymnasium.Env' were found in the file.")
        sys.exit(1)

    # 3. Instantiate and verify each found environment
    all_passed = True
    for env_class in env_classes:
        print(f"\n--- Testing class: {env_class.__name__} ---")
        try:
            # Attempt to instantiate the environment with default arguments
            env = env_class()
            
            # Run the strict Farama Gymnasium checker on the unwrapped environment
            print("Running gymnasium.utils.env_checker.check_env()...")
            check_env(env.unwrapped)
            print(f"SUCCESS: {env_class.__name__} passed all Gymnasium validation checks.")
            
        except Exception as e:
            print(f"FAILED: {env_class.__name__} encountered an error during validation.")
            traceback.print_exc()
            all_passed = False

    if not all_passed:
        print("\nValidation failed. Please review the tracebacks above and correct the environment.")
        sys.exit(1)
    else:
        print("\nAll environments successfully validated!")
        sys.exit(0)

if __name__ == "__main__":
    # Ensure a filepath was passed via command line arguments
    if len(sys.argv) < 2:
        print("Usage: python verify_env.py <path_to_generated_env_file.py>")
        sys.exit(1)
        
    target_filepath = sys.argv[1]
    verify_environment_file(target_filepath)