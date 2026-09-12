import sys
import ast

def verify_no_loops(filepath: str):
    """
    Scans a Python file using AST (Abstract Syntax Tree) to flag 
    the presence of 'for' or 'while' loops, warning the user/agent 
    to consider vectorization instead.
    """
    print(f"Scanning {filepath} for vectorization compliance...")
    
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

    loops_found = []
    
    # Walk the AST to find For, AsyncFor, and While loops
    for node in ast.walk(tree):
        if isinstance(node, (ast.For, ast.AsyncFor, ast.While)):
            loops_found.append(node.lineno)

    if loops_found:
        print("\n⚠️  WARNING: NATIVE LOOPS DETECTED ⚠️")
        print(f"Native Python loops found on lines: {', '.join(map(str, loops_found))}")
        print("NumPy code should ideally be vectorized. Are you sure these loops are necessary?")
        print("Consider using boolean masking, broadcasting, or np.vectorize/ufuncs instead.")
        print("If the loop is strictly necessary (e.g., iterating over files, not data), you may ignore this warning.")
        # Exit with 0 because loops aren't *strictly* broken code, just often a performance anti-pattern in NumPy
        sys.exit(0) 
    else:
        print("\n✅ SUCCESS: No native Python loops detected.")
        print("Code appears to rely on array vectorization.")
        sys.exit(0)

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python verify_vectorization.py <path_to_generated_script.py>")
        sys.exit(1)
        
    target_filepath = sys.argv[1]
    verify_no_loops(target_filepath)