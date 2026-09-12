import sys
import torch
import torch.nn as nn
import inspect
import importlib.util
import traceback

def verify_pytorch_rl_model(filepath: str):
    """
    Dynamically loads the python file, finds PyTorch modules, and attempts
    to verify Recurrent/Distributional RL architectural constraints.
    """
    print(f"Loading and verifying PyTorch architectures in {filepath}...")
    
    spec = importlib.util.spec_from_file_location("custom_rl_module", filepath)
    if spec is None or spec.loader is None:
        print(f"Error: Could not load specification for {filepath}")
        sys.exit(1)
        
    module = importlib.util.module_from_spec(spec)
    
    try:
        spec.loader.exec_module(module)
    except Exception as e:
        print(f"CRITICAL ERROR: Failed to execute module {filepath}.")
        traceback.print_exc()
        sys.exit(1)

    # Find classes that inherit from nn.Module
    model_classes = []
    for name, obj in inspect.getmembers(module, inspect.isclass):
        if issubclass(obj, nn.Module) and obj is not nn.Module:
            model_classes.append(obj)

    if not model_classes:
        print("WARNING: No subclasses of torch.nn.Module found.")
        sys.exit(0) # Not an absolute failure, might just be buffer code

    all_passed = True
    for model_cls in model_classes:
        print(f"\n--- Testing Architecture: {model_cls.__name__} ---")
        try:
            # We attempt a basic inspection. Actual instantiation requires knowing
            # the init args (input_dim, num_actions), so we inspect the forward signature.
            forward_sig = inspect.signature(model_cls.forward)
            params = list(forward_sig.parameters.keys())
            
            # Recurrent architectures should typically accept a hidden state
            has_hidden = any(p in ['hx', 'hidden', 'states'] for p in params)
            if not has_hidden:
                print(f"NOTICE: {model_cls.__name__}.forward() does not seem to explicitly accept hidden states.")
                print("If this is intended to be an R2D2 or Recurrent model, ensure 'hx' is an argument.")
            else:
                print(f"SUCCESS: {model_cls.__name__}.forward() correctly accepts hidden state arguments.")
            
            # Check for batch_first in LSTM/GRU if they are initialized in the AST
            # (A deeper AST check could be done, but this provides a baseline heuristic warning)
            
        except Exception as e:
            print(f"FAILED: Error analyzing {model_cls.__name__}.")
            traceback.print_exc()
            all_passed = False

    if not all_passed:
        print("\nArchitecture validation failed.")
        sys.exit(1)
    else:
        print("\nPyTorch RL Architecture heuristics passed!")
        sys.exit(0)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_architecture.py <path_to_model_file.py>")
        sys.exit(1)
        
    verify_pytorch_rl_model(sys.argv[1])