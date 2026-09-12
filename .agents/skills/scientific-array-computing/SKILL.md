---
name: scientific-array-computing
description: Generates optimized, vectorized numerical operations using NumPy. Enforces array broadcasting, universal functions (ufuncs), and memory-efficient views while strictly avoiding native Python loops.
risk: low
source: local
source_repo: antigravity-user/skills
source_type: custom
date_added: 2026-09-11
license: MIT
license_source: local
---

# **Scientific Array Computing (NumPy)**

> A deterministic process for writing highly optimized, C-backed mathematical and scientific computing operations using NumPy array programming.

## **Overview**

Produce efficient numerical code by leveraging NumPy's core strengths: continuous memory blocks, vectorized universal functions (ufuncs), and broadcasting. The goal is to eliminate native Python control flow (like for loops) when processing numerical data, resulting in operations that are orders of magnitude faster.

## **When to Use**

* When transforming, aggregating, or calculating statistics on large numerical datasets.  
* When implementing linear algebra operations (dot products, matrix inversions).  
* When generating grids, coordinate systems, or random numerical distributions.  
* When refactoring slow Python math code (e.g., list comprehensions over numbers) for performance.

**When NOT to use:**

* When processing highly heterogeneous data (e.g., mixed strings, dates, and nested JSON). Use pandas or polars instead.  
* When the task primarily involves relational data operations (SQL-like joins).  
* When deep learning automatic differentiation is required (use torch or jax).

## **The Core Process**

### **Step 1: Array Initialization and Allocation**

* Never use np.append() or np.concatenate() inside a loop. This forces memory reallocation on every iteration.  
* Pre-allocate arrays to their final size using np.zeros(), np.empty(), or np.ones(), or generate them directly via np.arange(), np.linspace(), or the modern random generator API (rng \= np.random.default\_rng(seed); rng.standard\_normal(...)).  
* Explicitly define the dtype (e.g., dtype=np.float32) if memory footprint is a concern.

### **Step 2: Vectorization (No Loops)**

* Replace all standard Python for loops and list comprehensions with vectorized NumPy equivalents.  
* Apply operations directly to the array object.  
  * *Example:* Instead of \[math.sin(x) for x in arr\], use np.sin(arr).  
* Use boolean masking for subset filtering (e.g., arr\[arr \> 0\]).  
* Use vectorized conditional functions instead of if/else branching:  
  * Two branches: np.where(condition, val\_if\_true, val\_if\_false).  
  * Multiple branches: np.select(condlist, choicelist, default=val).

### **Step 3: Broadcasting**

* When performing operations between arrays of different shapes, align their dimensions using np.newaxis (or None) to leverage broadcasting.  
* Avoid manually tiling or repeating arrays (e.g., np.tile) to make their shapes match before an operation. Let broadcasting handle the memory efficiently.  
* When performing reductions (e.g., np.sum, np.mean) intended for subsequent broadcasting, pass keepdims=True to preserve axes.  
* Prefer the @ operator for matrix multiplication over np.dot or explicit loops.

### **Step 4: Memory Management (Views vs. Copies)**

* Be intentional about when you are creating a *view* (which shares memory) versus a *copy* (which allocates new memory).  
* Basic slicing (arr\[:, 1:5\]) returns a view. Fancy indexing (arr\[\[1, 3, 5\]\]) returns a copy. Use .copy() explicitly if you intend to mutate a slice without affecting the original array.

## **Red Flags**

* **The for Loop:** Iterating over a NumPy array using a Python for loop (e.g., for val in my\_array:) is the biggest anti-pattern. It destroys performance.  
* **np.append in a loop:** Leads to quadratic time complexity due to constant reallocation.  
* **Using math module:** Using functions from Python's built-in math module on NumPy arrays will crash or force scalar evaluation. Always use np. equivalents (e.g., np.exp, np.sqrt).  
* **Ignoring dimensions:** Conflating 1D flat arrays of shape (N,) with 2D column vectors of shape (N, 1), which causes broadcasting to generate unintended (N, N) matrices and waste memory.

## **Verification**

After generating NumPy code, verify:

* \[ \] import numpy as np is used.  
* \[ \] There are zero Python for or while loops iterating over array elements.  
* \[ \] Vectorized branching (np.where, np.select, or boolean masking) is used instead of conditional element loops.  
* \[ \] Explicit dtypes are preserved across operations to prevent unintentional precision casting.  
* \[ \] The bundled verify\_vectorization.py script has been run against the generated file to statically check for looping anti-patterns.

## **Limitations**

* Some iterative algorithms (like certain types of recurrent sequences or dynamic programming) cannot be easily vectorized and may require Numba or Cython, but this skill focuses strictly on pure NumPy.