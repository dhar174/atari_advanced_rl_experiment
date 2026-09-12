---
name: sequence-replay-buffers
description: Implements high-performance, in-memory circular sequence buffers and Prioritized Experience Replay (PER) sum-trees using NumPy and PyTorch.
risk: low
source: local
source_repo: antigravity-user/skills
source_type: custom
date_added: 2026-09-11
license: MIT
license_source: local
---

# **In-Memory Sequence Replay Buffers**

> A deterministic process for engineering high-performance memory structures for Reinforcement Learning, specifically focusing on Circular Replay Buffers, Sequence/Trajectory extraction, and Sum-Trees for Prioritized Experience Replay (PER).

## **Overview**

Design and implement efficient memory structures to store and sample RL transitions. The goal is to eliminate slow, dynamic memory reallocation (like Python lists) in favor of statically sized, pre-allocated contiguous memory blocks (NumPy arrays or PyTorch tensors) managed by circular pointers.

## **When to Use**

* When building custom off-policy algorithms (e.g., DQN, SAC, DDPG) that require an experience replay buffer.  
* When implementing a Prioritized Experience Replay (PER) memory using a Sum-Tree data structure.  
* When extending a buffer to sample sequential trajectories (e.g., for Recurrent Neural Networks like R2D2), requiring padding and episode boundary handling.

**When NOT to use:**

* When using standard out-of-the-box Stable-Baselines3 algorithms, which already have optimized C++ backed buffers (use train\_sb3\_agent).  
* When dealing with offline RL datasets that exceed RAM capacity (requires disk-backed memory mapped files or libraries like HuggingFace datasets).

## **The Core Process**

### **Step 1: Pre-allocation and Pointer Arithmetic**

* **Never use list.append() or np.append().** Memory reallocation at every step will bottleneck the entire training loop.  
* Pre-allocate arrays to max\_capacity in the \_\_init\_\_ method (e.g., self.states \= np.zeros((max\_capacity, state\_dim), dtype=np.float32)).  
* Manage a self.ptr and self.size integer variable. Update the pointer using modulo arithmetic: self.ptr \= (self.ptr \+ 1\) % self.max\_capacity. Ensure size caps at capacity: self.size \= min(self.size \+ 1, self.max\_capacity).

### **Step 2: Sum-Tree Implementation (PER)**

* Standard priority sampling by sorting or computing probabilities over the entire buffer is ![][image1] and will paralyze training. You MUST use a Sum-Tree (a binary tree implemented as a flat 1D array) to achieve ![][image2] updates and sampling.  
* The tree array size should be 2 \* max\_capacity \- 1\. The leaf nodes (the second half of the array) store the priorities, while the parent nodes store the sum of their children.  
* When updating a priority, propagate the difference (![][image3]) up to the root node iteratively. In a flat array representation, calculate the parent index using parent\_idx \= (child\_idx \- 1\) // 2\.

### **Step 3: Sequence Extraction and Episode Boundaries**

* When extracting sequences for recurrent algorithms (e.g., shape \[batch\_size, seq\_len, ... \]), standard Python slicing will fail if the sequence wraps around the circular buffer boundary. You MUST use modulo indexing: indices \= (start\_idx \+ np.arange(seq\_len)) % self.max\_capacity.  
* You must also prevent sequences from crossing episode boundaries.  
* Track terminal states (done=True). If a sampled sequence crosses a done flag, pad the remainder of the sequence with zeros (or a designated padding value) and create a corresponding mask tensor to ignore these padded steps during loss calculation.

### **Step 4: Device Management**

* By default, keep the replay buffer in CPU RAM (NumPy or torch.Tensor on cpu). Moving millions of transitions to the GPU upfront usually causes Out-Of-Memory (OOM) errors.  
* Cast batches to the GPU device only *after* they are sampled from the buffer.

## **Red Flags**

* **Dynamic Appending:** Using .append() on a list to add experiences, causing ![][image1] memory copies as the list grows.  
* ![][image1] **PER Sampling:** Calculating p\_i / sum(p) over a standard array for Prioritized Replay instead of using a Sum-Tree.  
* **Leaking Episode Boundaries:** Sampling a continuous sequence of ![][image4] frames that starts at the end of Episode A and bleeds into the start of Episode B, tricking the RNN into learning false causal links.  
* **Storing Tensors with Gradients:** Storing PyTorch tensors that still have requires\_grad=True in the buffer, causing catastrophic memory leaks. Always use .detach().cpu().numpy().

## **Verification**

After generating the Replay Buffer components, ensure:

* \[ \] Arrays are initialized with explicit dtype and fixed max\_capacity.  
* \[ \] Insertions use indexing (e.g., self.actions\[self.ptr\] \= action) instead of appending.  
* \[ \] The bundled verify\_buffer.py script has been run to validate against dynamic list anti-patterns.  
* \[ \] If sequence sampling is included, a mechanism exists to mask or pad across done flags.  
* \[ \] If PER is included, tree propagation updates the root node value.

## **Limitations**

* Native Python implementations of Sum-Trees are relatively fast, but for extreme scale, Cython or C++ extensions (like those in cpprb) are preferred. This skill focuses on the maximum achievable performance in pure Python.

[image1]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAADMAAAAaCAYAAAAaAmTUAAAFc0lEQVR4AeyXb2hbVRTA30u7Ju3iP9K0mqZp2gbiWNXaMucfNqxgcQ5UZDBxgoMgCip+UPZB0M+jTF23b/pBhfaDOKYwh7gxi3NDySz7I3OtmjRtk+jaxuomrGuTxt95TR4vyXupGYHBWDkn595zzj33nHPPeffWptxAfzeDKXeYbrfb6ff7HeV0KpFVYq/sybS0tLhaW1v7fT7ftra2tnU4UQNaAkF019fX77fZbHZLpQoFTqfTlc1mh9rb29tWW2oWjMrCzTgWrq2tHcIxt6qqdnCQgMYIboOZUQL3sukHyPZEo9F/oDp4PJ5G1n4PZnM4j50uXYEBCduVk+V14l6v956JiYnJ5eXlwUwmM9jR0XEbqpZQEExvb+8agtjN4k9Z/Ork5OQWcFjQ5XJtxcoIwR1h0/sZG0Gtqal5i4C/m5qaOm8UyDiZTM5hYxN2n2Z+Cbwd/W1QHVg3kE6nW2H8gJ116Hvj8fjPzJXp6ekT8OLIX5G5FerBSCCzs7P7yO5LOLwdA6eMi0ZHR5eYS+aXoSFQBTUgy+vZ7AkScEBjWPwQQA96uxAn2Gc7FdDMWIe6ujoXk/OxWOx3qBGyTIZZu5NEtjM2BT2YVCoVQvll8G2ONmymjQN/wo+CfZSObMxQUVgjpxbB2WInlPxfc3PzWtZ7l5aWDsP7ErybeR9UB05OSu8CjDRYAOiOwfgXfBg0BS0YajOA8rtojOPYF9DVwLmGP1GiLB2s2cz4JBldgJqC3W6XU8iybA6FYXAR53eydz1jDbBzL36YJpIynEfpLPgkqFcFYx20YGj0F+DcBR7kVC5CreAOBF5QBzYXXhdUq29dUDTA0SCsXyVgyvEM+iPw+jjNbvgKHwCx42f+m8zNkDUi8wWDQaeZ3CbfcZQeRQjJjkDLQQdCyfCUw+GQI1dY5IEn94pkjqE54PhGdE+LlMa+Ql9+wrgO3AEiVu/kpP4imSnmVvALAt/CwoJ5MA0NDbegIE01j8UEY0tA/hRCiHpsfHz8MmMNcPIqgyugKeT7BWelHzQdjEjipA+eoan9MOXjIJkv6RdkRqhjP700jQKtzHIMyfTfuXEJoeHls7kFwRxOfQ7935DvF8pZzzoncJGAPsNIC7iVsWW/IDfCWkpRDsDI08Y2vi7yyZVANIbFj8pnU/oqgHw3zVhyl8C3BDLZhbNR6RejEvfGEPM/wHdIUDdzOSmmZWEe3RkzDRsXmpzGOYQeNu2ElgD3wQZkcj981NjYuK9IQcqzFmebivj6lEz24EDBvSVCeicCPQg2sf5yzhem5oDOrUjS9JvcdQwLQcpManQAtpxOSC5PxjpQz4/hyFcwPuYr9Ebu8mS6AmRTbnQJyLfCKfwNBAJu1j9EQGbZ1C5DVizi6FGo+AKxBHmfjZHYgudSXluCUXg6nGbDfgxu4vI8SQA7cvg1vL0oP4fOm2SypMnJZgrjYXA9ejp0dnY2+f3+MGU8g41+7J/F5n4UCh6rJOgMvMPIVyvdWvR62Od4LBYzvc+0YFCS988pHA6i/CJ4FbzEBiEW3gf/W3Qki5ASyHLs3+Dwg7m7QlOIRCIzrH2AtaoBX0eYAXWQBCF/lj48oTNNBiRCPkDybDpuItZYejDaTFEyGL6A4QPgId5nSfhWQSBaAbJ/lOAXCWrjCqf6v9h/hISdo2d/srJeHIyVXll+IpFIcYoDbBgyPk/KLqpAyL8XLgJ5HnyvuGfzZoRWJRgxxCkegoZp9Negpm8n+NcCKu85Kc9j3E0lX0SjwaoFg9EsJbBXKI1ftXLj34vHOfUk5f++2AYtoZrBKFICbLonFov9aLljhQJO/Aj9+yHLVu3dqgbDhtcVbgZzXdNfZvP/AAAA//9A43hQAAAABklEQVQDAOwiX1PeQ0a1AAAAAElFTkSuQmCC>

[image2]: <data:image/png;base64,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>

[image3]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABEAAAAZCAYAAADXPsWXAAABoklEQVR4AeySMUvDYBCG/dJmkAoOEoW2aZsGB+2sRRAdBEFBBAe3LhVcKtK/4SIq/gkRuhZEF3FRf0NbKs2gxUGwODXx+YIGYpKK6KBgeF/u8t3dm7vLpwz9wPM3REQmk9mGS59NHDmOrusFIcQePDRNc3yQUJSIUBSlTOEoLPT7/Q1sJEJFGGGaiklYgg4sp1KpMWwowkSYQGw5jnNCBzXsGZyJxWIroQocBkTS6bTJeQ6BeqfTeWGsA94dlHfy+bwcj1c/PoqIeDxe4ss1y7IeZWqv17vCXsKibduh3fhEstlsDgG5yDpFLrrd7jPOESTkVMO68YmQVaLtc+utCwpdsI8LnBs4y5iBe+OJ0IWBQJGCGsk+NJvNJ2JyN4LArqZpI1gPnghdbHJabzQaD9gAWLAc8ZrAQiKRmMd6cEWSyaTOyRyJp9hQyG740DFBwYKr/MVhfBeuiKqq67S7yry3XLS7KJKzL6uwy/zFRelLKoZhTOBUoEpQH0RyNCgh6Kry3o3SarXu2+32FBRf5Jq8jFLRHUc63+G/SHB7v2cnrwAAAP//LlAhmgAAAAZJREFUAwAQ3K0zxpFTFwAAAABJRU5ErkJggg==>

[image4]: <data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAABMAAAAaCAYAAABVX2cEAAAB9UlEQVR4AeySu0srURDGdzeJcl9eLxcMxJCEkELRQlFES0FEsPFRKvhX+J/YWVkqPipBfGCpqFiIhUXIm2gQn/goTLL+ZnHXPW4a0U6X+XbOnJn9zpxvx9A+8fmKZNFotB+cA1MQiUTWwuHwD1vWRCLREIvF1iXnwnIwGPwlNYpm2Wx2GzSRmAVPuq73+3y+DtaWJZPJ20wmM0gwDpYqlcpP6sdKpdI9saaQyQbdNEJSb5rmNHEdmAA6cFuMYKVQKDziHfOQ0UmkWq1eQrhA1QkY4UryMUvL/LxbDcM4xivmIYOoncIT2j+FcJ7qZjAMLAuFQtJ5HVfMWRuul4eMXBeEB3iNDxbx12AyHo//xWt+v78FCW5zudyVxG4oZOj1j27+l8vlrBTl83m55hrrHg7ow2t03YbfBR5TyGy9isXixUtlGfI5WdPNlIwJvhtCj15So5BxuqUXCRNYxoc7LPbAEIf1QV5TL/LKaMjv70WnQ0nYSKVSN3QzQ9wIxJ/V0ovcKxl6yV9qgCwtCTfoaINY9GuF+Ih1TXOuSfudFP6h6gEolk6nS+RlTC5JKJ0TO2bQ0QBDecfOFhgNBAJXxM5csWcZHS9y2D44szZqvAzuv8mA/gb6C+rxq29rGZNjaoeAZ77sWuea9sZH/DfZ+9X7Ipo9AwAA///h+jPeAAAABklEQVQDAF4PzTW+CzniAAAAAElFTkSuQmCC>