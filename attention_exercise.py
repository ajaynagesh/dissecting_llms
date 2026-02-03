"""
Attention Implementation Exercise
=================================

Fill in the TODO sections to implement attention from scratch.
Work through Parts 1-4 in order.

Run with: python docs/attention_exercise_TODO.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# ============================================================================
# PART 1: Single-Head Attention
# ============================================================================

def single_head_attention(x, W_q, W_k, W_v):
    """
    Implement basic single-head attention.

    Args:
        x: input tensor (B, T, D) - batch, sequence length, dimension
        W_q: query weight matrix (D, D)
        W_k: key weight matrix (D, D)
        W_v: value weight matrix (D, D)

    Returns:
        output: (B, T, D)
        attn_weights: (B, T, T) - for visualization

    Formula: Attention(Q,K,V) = softmax(QK^T / sqrt(d_k)) @ V

    Hints:
        - Q = x @ W_q  (matrix multiply)
        - K.transpose(-2, -1) swaps last two dimensions
        - F.softmax(scores, dim=-1) for softmax over last dim
    """
    # TODO: Step 1 - Create Q, K, V by multiplying x with weight matrices
    Q = None  # ???
    K = None  # ???
    V = None  # ???

    # TODO: Step 2 - Compute attention scores (QK^T)
    scores = None  # ???

    # TODO: Step 3 - Scale by sqrt(d_k) for numerical stability
    d_k = None  # ??? (hint: dimension of keys)
    scores = None  # ???

    # TODO: Step 4 - Apply softmax to get attention weights
    attn_weights = None  # ???

    # TODO: Step 5 - Multiply attention weights by V
    output = None  # ???

    return output, attn_weights


# ============================================================================
# PART 2: Causal Masking
# ============================================================================

def causal_attention(x, W_q, W_k, W_v):
    """
    Attention with causal mask - tokens cannot attend to future positions.

    Same as Part 1, but add masking before softmax.

    Hints:
        - torch.triu(matrix, diagonal=1) gives upper triangle
        - scores.masked_fill(mask, float('-inf')) sets masked positions to -inf
        - After softmax, -inf becomes 0
    """
    Q = x @ W_q
    K = x @ W_k
    V = x @ W_v

    B, T, D = x.shape
    d_k = D

    scores = Q @ K.transpose(-2, -1) / math.sqrt(d_k)

    # TODO: Create causal mask (upper triangle should be True)
    # Shape should be (T, T)
    mask = None  # ???

    # TODO: Apply mask - set masked positions to -infinity
    scores = None  # ???

    attn_weights = F.softmax(scores, dim=-1)
    output = attn_weights @ V

    return output, attn_weights


# ============================================================================
# PART 3: Multi-Head Attention
# ============================================================================

def multi_head_attention(x, W_q, W_k, W_v, W_o, n_heads):
    """
    Multi-head attention: run multiple attention heads in parallel.

    Args:
        x: input (B, T, D)
        W_q, W_k, W_v: projections (D, D)
        W_o: output projection (D, D)
        n_heads: number of attention heads

    Key insight: We split D dimensions into n_heads groups of head_dim each.

    Hints:
        - head_dim = D // n_heads
        - Reshape (B, T, D) -> (B, T, n_heads, head_dim) -> (B, n_heads, T, head_dim)
        - Use .view() to reshape, .transpose(1, 2) to swap dims
        - At the end, reverse the reshape and apply W_o
    """
    B, T, D = x.shape
    head_dim = D // n_heads

    # Project to Q, K, V
    Q = x @ W_q  # (B, T, D)
    K = x @ W_k
    V = x @ W_v

    # TODO: Reshape Q from (B, T, D) to (B, n_heads, T, head_dim)
    # Step 1: view as (B, T, n_heads, head_dim)
    # Step 2: transpose to (B, n_heads, T, head_dim)
    Q = None  # ???
    K = None  # ???
    V = None  # ???

    # TODO: Compute attention scores for each head
    # Use head_dim for scaling, not D!
    scores = None  # ???

    # Causal mask (provided)
    mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
    scores = scores.masked_fill(mask, float('-inf'))

    attn_weights = F.softmax(scores, dim=-1)

    # TODO: Apply attention weights to V
    out = None  # ???  shape should be (B, n_heads, T, head_dim)

    # TODO: Reshape back from (B, n_heads, T, head_dim) to (B, T, D)
    # Step 1: transpose to (B, T, n_heads, head_dim)
    # Step 2: view as (B, T, D)
    # Hint: use .contiguous() before .view()
    out = None  # ???

    # TODO: Apply output projection
    out = None  # ???

    return out, attn_weights


# ============================================================================
# PART 4: nn.Module Version
# ============================================================================

class MinimalAttention(nn.Module):
    """
    Attention as a PyTorch module with learnable parameters.

    This is similar to nanochat's CausalSelfAttention class.
    """

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads

        # TODO: Define the four linear layers (no bias)
        # W_q: projects input to queries
        # W_k: projects input to keys
        # W_v: projects input to values
        # W_o: projects concatenated heads to output
        self.W_q = None  # nn.Linear(???, ???, bias=False)
        self.W_k = None  # ???
        self.W_v = None  # ???
        self.W_o = None  # ???

    def forward(self, x):
        B, T, D = x.shape

        # TODO: Implement the forward pass
        # 1. Project x to Q, K, V using self.W_q, self.W_k, self.W_v
        # 2. Reshape to (B, n_heads, T, head_dim)
        # 3. Compute scaled dot-product attention with causal mask
        # 4. Reshape back to (B, T, D)
        # 5. Apply output projection self.W_o

        output = None  # ???

        return output


# ============================================================================
# TEST CODE - Don't modify below this line
# ============================================================================

def test_part1():
    print("\n" + "=" * 50)
    print("Testing PART 1: Single-Head Attention")
    print("=" * 50)

    torch.manual_seed(42)
    B, T, D = 1, 4, 8
    x = torch.randn(B, T, D)
    W_q = torch.randn(D, D) * 0.1
    W_k = torch.randn(D, D) * 0.1
    W_v = torch.randn(D, D) * 0.1

    try:
        out, attn = single_head_attention(x, W_q, W_k, W_v)
        if out is None:
            print("❌ Not implemented yet - output is None")
            return False

        assert out.shape == (B, T, D), f"Wrong output shape: {out.shape}"
        assert attn.shape == (B, T, T), f"Wrong attention shape: {attn.shape}"

        # Check attention weights sum to 1
        row_sums = attn.sum(dim=-1)
        assert torch.allclose(row_sums, torch.ones_like(row_sums), atol=1e-5), \
            "Attention weights should sum to 1"

        print("✅ Part 1 passed!")
        print(f"   Output shape: {out.shape}")
        print(f"   Attention weights:\n{attn[0].detach().numpy().round(3)}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_part2():
    print("\n" + "=" * 50)
    print("Testing PART 2: Causal Attention")
    print("=" * 50)

    torch.manual_seed(42)
    B, T, D = 1, 4, 8
    x = torch.randn(B, T, D)
    W_q = torch.randn(D, D) * 0.1
    W_k = torch.randn(D, D) * 0.1
    W_v = torch.randn(D, D) * 0.1

    try:
        out, attn = causal_attention(x, W_q, W_k, W_v)
        if out is None:
            print("❌ Not implemented yet - output is None")
            return False

        # Check upper triangle is zero (causal)
        upper = torch.triu(attn[0], diagonal=1)
        assert torch.allclose(upper, torch.zeros_like(upper), atol=1e-5), \
            "Upper triangle should be 0 (causal mask)"

        print("✅ Part 2 passed!")
        print(f"   Causal attention weights:\n{attn[0].detach().numpy().round(3)}")
        print("   Notice: upper triangle is 0!")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_part3():
    print("\n" + "=" * 50)
    print("Testing PART 3: Multi-Head Attention")
    print("=" * 50)

    torch.manual_seed(42)
    B, T, D = 1, 4, 8
    n_heads = 2
    x = torch.randn(B, T, D)
    W_q = torch.randn(D, D) * 0.1
    W_k = torch.randn(D, D) * 0.1
    W_v = torch.randn(D, D) * 0.1
    W_o = torch.randn(D, D) * 0.1

    try:
        out, attn = multi_head_attention(x, W_q, W_k, W_v, W_o, n_heads)
        if out is None:
            print("❌ Not implemented yet - output is None")
            return False

        assert out.shape == (B, T, D), f"Wrong output shape: {out.shape}"
        assert attn.shape == (B, n_heads, T, T), f"Wrong attention shape: {attn.shape}"

        print("✅ Part 3 passed!")
        print(f"   Output shape: {out.shape}")
        print(f"   Head 0:\n{attn[0, 0].detach().numpy().round(3)}")
        print(f"   Head 1:\n{attn[0, 1].detach().numpy().round(3)}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


def test_part4():
    print("\n" + "=" * 50)
    print("Testing PART 4: nn.Module Attention")
    print("=" * 50)

    torch.manual_seed(42)
    B, T, D = 1, 4, 8
    n_heads = 2
    x = torch.randn(B, T, D)

    try:
        model = MinimalAttention(d_model=D, n_heads=n_heads)
        if model.W_q is None:
            print("❌ Not implemented yet - W_q is None")
            return False

        out = model(x)
        if out is None:
            print("❌ Not implemented yet - output is None")
            return False

        assert out.shape == (B, T, D), f"Wrong output shape: {out.shape}"

        n_params = sum(p.numel() for p in model.parameters())
        expected = 4 * D * D  # W_q, W_k, W_v, W_o
        assert n_params == expected, f"Wrong param count: {n_params} vs {expected}"

        print("✅ Part 4 passed!")
        print(f"   Output shape: {out.shape}")
        print(f"   Parameters: {n_params}")
        return True
    except Exception as e:
        print(f"❌ Error: {e}")
        return False


if __name__ == "__main__":
    print("=" * 60)
    print("ATTENTION IMPLEMENTATION EXERCISE")
    print("=" * 60)
    print("\nFill in the TODOs and run this file to test your implementation.")
    print("Complete the parts in order: 1 → 2 → 3 → 4\n")

    results = []
    results.append(("Part 1", test_part1()))
    results.append(("Part 2", test_part2()))
    results.append(("Part 3", test_part3()))
    results.append(("Part 4", test_part4()))

    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    for name, passed in results:
        status = "✅" if passed else "❌"
        print(f"  {status} {name}")

    all_passed = all(p for _, p in results)
    if all_passed:
        print("\n🎉 Congratulations! All parts complete!")
    else:
        print("\n💪 Keep going! Fill in the remaining TODOs.")
