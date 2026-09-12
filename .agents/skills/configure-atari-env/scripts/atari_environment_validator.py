import sys
import traceback
import gymnasium as gym

def verify_atari_setup():
    """
    Verifies that ale-py is installed, ROMs are accessible, 
    and the modern ALE/ namespace is fully functional.
    """
    print("Verifying Atari Emulator bindings and ROMs...")
    
    test_env_id = "ALE/Pong-v5"
    
    try:
        # Attempt to create the raw environment
        env = gym.make(test_env_id)
        obs, info = env.reset()
        
        print(f"SUCCESS: Successfully instantiated {test_env_id}.")
        print(f"Observation Space: {env.observation_space}")
        print(f"Action Space: {env.action_space}")
        
        # Verify it's outputting pixel arrays
        if len(obs.shape) != 3:
            print(f"WARNING: Expected 3D observation shape for Atari, got {obs.shape}")
        else:
            print("Observation shape looks correct (H, W, C).")
            
        env.close()
        sys.exit(0)
        
    except gym.error.NameNotFound:
        print(f"CRITICAL ERROR: Environment {test_env_id} not found.")
        print("This usually means 'gymnasium[atari]' is not installed correctly.")
        sys.exit(1)
        
    except Exception as e:
        error_msg = str(e).lower()
        if "rom" in error_msg or "license" in error_msg:
            print("CRITICAL ERROR: ROMs are missing or license not accepted.")
            print("Run: pip install 'gymnasium[accept-rom-license]' OR 'AutoROM --accept-license'")
        else:
            print("CRITICAL ERROR: Failed to instantiate environment.")
            traceback.print_exc()
        sys.exit(1)

if __name__ == "__main__":
    verify_atari_setup()