KV cache: During generation, save the already-computed Key and Value vectors → reuse them for the next token → avoid recomputing the whole previous sequence.

Imagine generating:

The cat

To predict the next token, attention needs K/V for:

The | cat

After generating "sat":

The | cat | sat

Without KV cache, we recompute K/V again for:

The | cat | sat

With KV cache:

Previous K,V → CACHE
                  ↓
New token → calculate only its K,V
                  ↓
        append to cache
                  ↓
          attention

Step 1: "The"
        calculate K,V → cache

Step 2: "cat"
        calculate K,V for cat
        + reuse The's K,V

Step 3: "sat"
        calculate K,V for sat
        + reuse The, cat

Why only K and V?

Because during autoregressive generation, the previous tokens' K/V don't change. The new query asks the question for the newly generated token, while the old K/V are still valid.

This is a speed/memory tradeoff: we store more data in memory so we don't repeatedly recompute it.



