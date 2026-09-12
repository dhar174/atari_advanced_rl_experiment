import sys
import ast

def verify_buffer_no_append(filepath: str):
    """
    Scans a Python file using AST to flag the usage of dynamic list appends,
    which is a catastrophic performance anti-pattern for Replay Buffers.
    """
    print(f"Scanning {filepath} for buffer allocation anti-patterns...")
    
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            source_code = f.read()
    except FileNotFoundError:
        print(f"Error: Could not find file {filepath}")
        sys.exit(1)

    try:
        tree = ast.parse(source_code)
    except SyntaxError as e:
        print(f"Syntax Error in generated code: {e}")
        sys.exit(1)

    append_calls = []
    
    # Walk the AST to find .append() or np.append calls
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            # Check for obj.append()
            if isinstance(node.func, ast.Attribute):
                if node.func.attr == 'append':
                    append_calls.append(node.lineno)

    if append_calls:
        print("\n⚠️  WARNING: DYNAMIC APPEND DETECTED ⚠️")
        print(f".append() calls found on lines: {', '.join(map(str, append_calls))}")
        print("Replay Buffers MUST use pre-allocated NumPy or PyTorch arrays.")
        print("Using list.append() causes memory reallocations that will bottleneck training.")
        print("Please refactor to use pointer arithmetic (e.g., self.buffer[self.ptr] = data).")
        sys.exit(1) # We exit with 1 here because this is a strict constraint for this skill
    else:
        print("\n✅ SUCCESS: No .append() anti-patterns detected.")
        print("Buffer appears to use static memory allocation.")
        sys.exit(0)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_buffer.py <path_to_generated_buffer_script.py>")
        sys.exit(1)
        
    target_filepath = sys.argv[1]
    verify_buffer_no_append(target_filepath)