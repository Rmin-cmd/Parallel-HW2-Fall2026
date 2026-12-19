# Parallel Heat Diffusion Simulator — Predictions

These predictions were written **before the Task 2 performance sweep**.

They are based on the algorithm, OpenMP behavior, row-major memory layout, and general computer-architecture expectations. They are not based on Task 2 timing results.

I will keep the distinction between:

- **Prediction before experiment:** what I expect before measurement.
- **Conclusion after experiment:** what the measured results eventually show.

The predictions below must not later be rewritten to match observed results.

---

## 1. Task 2a — Loop order

### Row-based version

The row-based version uses:

- outer loop: rows
- inner loop: columns

The grid is stored in row-major order, so consecutive column indices within one row correspond to consecutive locations in memory.

### Prediction before experiment

I predict that the **row-based version will be faster than the column-based version**, especially for the larger workload.

The reason is that its inner loop accesses adjacent elements of `old` and writes adjacent elements of `new`. This should make better use of cache lines, hardware prefetching, and spatial locality.

Because each cache line contains several consecutive `double` values, walking horizontally through a row should use most of the data brought into a cache line before moving to another line.

I therefore expect:

- lower execution time for row-based traversal,
- higher MLUPS for row-based traversal,
- and potentially more favorable cache-related measurements.

I do **not** predict an exact speedup because this must be measured.

---

## 2. Task 2a — Column-based version

The column-based version uses:

- outer loop: columns
- inner loop: rows

The data layout remains row-major.

### Prediction before experiment

I predict that the column-based traversal will generally perform worse than row-based traversal because consecutive iterations of its inner loop access positions approximately one whole row apart in memory.

For a `1024 × 1024` grid, moving from `(i,j)` to `(i+1,j)` changes the central array index by `C = 1024`, so accesses are separated by:

`1024 × sizeof(double) = 8192 bytes`

for the central grid position.

This is much less favorable for spatial locality than moving between adjacent columns.

I therefore expect the column-based implementation to:

- take longer,
- achieve lower MLUPS,
- and possibly exhibit less favorable cache behavior.

The exact cache-counter behavior cannot be predicted confidently because hardware counters include effects from several cache levels and from the complete process being profiled.

---

## 3. Task 2a — Thread-count effect

Task 2a compares both loop orders at:

- `N = 2`
- `N = H`

with the current expected `H = 16`, assuming CPU availability has not changed.

### Prediction before experiment

I expect increasing the thread count from 2 to H to reduce execution time for both versions initially, but I do **not** expect ideal linear scaling.

The computation performs relatively little arithmetic per lattice update and repeatedly reads and writes large arrays. Therefore, shared cache behavior, memory traffic, OpenMP overhead, and SMT may limit scaling.

I expect the row-based implementation to retain its locality advantage at both thread counts.

I will not claim that either implementation is memory-bandwidth limited unless measurements provide evidence for that conclusion.

---

## 4. Task 2a — Cache profiling

Both loop-order versions will be profiled at `N = H`.

### Prediction before experiment

I expect the row-major traversal to make better use of cache lines than the column traversal.

Possible supporting evidence could include differences in:

- `cache-misses`,
- `L1-dcache-load-misses`,
- cache misses normalized by lattice updates,
- L1 data-cache load misses normalized by lattice updates,
- execution time,
- MLUPS.

However, I will not assume beforehand that every cache-miss counter must be numerically lower for the row-based version.

A counter result that contradicts the simple locality prediction will be treated as something to investigate rather than ignored.

---

# Task 2b — Scheduling

The row-based version at `N = H` will compare:

- `static`
- `static,1`
- `dynamic,1`
- `dynamic,16`
- `guided,1`

The underlying Jacobi work is otherwise unchanged.

---

## 5. Similarity of row costs

### Prediction before experiment

I expect the cost of different interior rows to be approximately equal.

Every interior row contains the same number of interior cells, and every interior cell performs the same stencil calculation using the required `update_cell()` function.

There is no conditional work that depends on temperature, and unchanged cells cannot be skipped.

Therefore there should be little algorithmic load imbalance between rows.

Any imbalance that appears should mainly come from runtime/system effects rather than different amounts of Jacobi arithmetic per row.

---

## 6. `schedule(static)` with no chunk

### Prediction before experiment

I predict that plain block `static` scheduling will be one of the best, and probably the best, scheduling choices for this workload.

Reasons:

- row costs are nearly uniform,
- the iteration assignment can be determined with very little runtime scheduling work,
- each thread receives contiguous groups of rows,
- contiguous row ownership should have good spatial behavior,
- there is little need for dynamic load balancing.

---

## 7. `schedule(static,1)`

### Prediction before experiment

I predict that `static,1` may be somewhat slower than block `static`.

It distributes rows cyclically among threads instead of giving each thread one contiguous block of rows.

The scheduling itself is still static and relatively cheap, so I do not expect an enormous scheduling overhead. However, cyclic row ownership may provide less favorable locality and can cause multiple threads to work on nearby rows throughout the grid.

Because the work per row is already balanced, I do not expect `static,1` to provide a load-balancing advantage over block `static`.

---

## 8. `schedule(dynamic,1)`

### Prediction before experiment

I expect `dynamic,1` to be among the slower scheduling choices.

Each row is a relatively regular unit of work, so dynamically assigning individual rows provides little expected load-balancing benefit.

In return, the runtime must repeatedly coordinate acquisition of new work.

With many rows and 100 timesteps, that scheduling cost is repeated many times.

Therefore I predict that the additional runtime scheduling overhead will outweigh any benefit from dynamic load balancing.

---

## 9. `schedule(dynamic,16)`

### Prediction before experiment

I expect `dynamic,16` to perform better than `dynamic,1` because each runtime scheduling decision assigns a larger block of work.

That should reduce the number of scheduling operations.

However, because row costs are already similar, I still expect it to provide little advantage over static block scheduling.

My tentative expected ordering is therefore:

`static` faster than `dynamic,16` faster than `dynamic,1`

but the actual order must be established by measurement.

---

## 10. `schedule(guided,1)`

### Prediction before experiment

I expect guided scheduling to reduce scheduling overhead compared with repeatedly requesting single rows using `dynamic,1`, because it begins with larger chunks and reduces the chunk size as work is consumed.

Nevertheless, I do not expect its load-balancing mechanism to provide much benefit for this uniform row workload.

It may therefore be slower than plain `static`, while potentially being competitive with or faster than `dynamic,1`.

The exact ordering relative to `static,1` and `dynamic,16` is uncertain and must be measured.

---

# Task 2c — Tiling

The tiled versions use:

- `16 × 16`
- `32 × 32`
- `64 × 64`

tiles.

They will be compared with the untiled row version for:

- `G = 1024`
- `G = 2048`
- `N = H`
- `K = 100`

Each tile is processed internally in row-major order.

A single parallel loop distributes flattened tile IDs.

---

## 11. General tiling prediction

### Prediction before experiment

Tiling may improve temporal and cache locality because work is restricted to smaller two-dimensional regions of the arrays before proceeding elsewhere.

However, this Jacobi stencil already has a favorable row-major traversal in the untiled implementation.

The untiled implementation reads neighboring rows sequentially, so hardware caches and prefetching may already exploit much of the available locality.

Therefore I do **not** assume that tiling must improve performance.

Tiling may instead add overhead from:

- calculating tile coordinates,
- calculating tile bounds,
- handling partial tiles,
- executing additional loop levels,
- distributing more work units.

My prediction is therefore that the improvement, if any, will probably be modest rather than dramatic.

It is also possible that all tiled versions will be slower than the untiled row implementation.

---

## 12. `16 × 16` tiles

### Prediction before experiment

I expect `16 × 16` tiles to provide a relatively small working region, which could help cache reuse.

However, this size creates many tiles.

The larger tile count means:

- more tile-index calculations,
- more tile-loop overhead,
- more scheduling units.

Therefore I predict that `16 × 16` may suffer from excessive tile-management overhead even if its locality is good.

---

## 13. `32 × 32` tiles

### Prediction before experiment

I predict that `32 × 32` may provide a reasonable compromise between locality and tile-management overhead.

It contains enough cells that the overhead of entering and calculating each tile is amortized over more lattice updates than with `16 × 16`, while still restricting work to a relatively compact region.

Of the three specified tile sizes, my tentative prediction is that `32 × 32` has a good chance of being the best tiled size.

This is only a prediction and must not be rewritten if another size wins.

---

## 14. `64 × 64` tiles

### Prediction before experiment

I expect `64 × 64` to incur less tile-management overhead than the smaller tile sizes because there are fewer tiles.

However, its larger working region may provide less cache-locality benefit than smaller tiles.

It could therefore perform well if tile overhead is more important than the additional locality obtained from smaller tiles.

I cannot confidently predict whether `32 × 32` or `64 × 64` will be faster.

---

## 15. Does the best tile size depend on grid size?

### Prediction before experiment

Yes, I think it **may** depend on grid size.

For `G = 1024`, the untiled traversal may already interact reasonably well with the cache hierarchy, so additional tiling may provide little benefit.

For `G = 2048`, the arrays are substantially larger, so cache behavior may become more important and a tiled version may have a better opportunity to improve locality.

However, tile dimensions are mainly related to the working-set behavior inside each tile and the cache hierarchy, so the same tile size could still be best for both grids.

I will determine this from measurements rather than assuming the answer.

---

## 16. Does tiling improve locality or just add overhead?

### Prediction before experiment

I expect both effects to exist:

- tiling introduces additional control/indexing overhead,
- but it may improve locality.

The important question is which effect dominates.

If a tiled version is faster than untiled and the available normalized cache counters also improve, that would support the interpretation that improved locality contributed to the performance improvement.

If tiling is slower while cache behavior is similar, that would support the interpretation that tile-management overhead dominates.

If cache counters improve but execution time becomes worse, that would show that improved cache behavior alone was insufficient to compensate for tiling overhead.

Therefore timing and counters must be considered together.

---

# False sharing prediction

## 17. Can column decomposition cause false sharing at boundaries between thread-owned columns?

### Prediction before experiment

Yes, column decomposition **can** create a false-sharing risk.

The `new` array is row-major. Adjacent columns of the same row are adjacent `double` values in memory.

If two threads own neighboring columns, each thread may write different elements that reside on the same cache line.

Although the threads are not writing the same array element and therefore there is no data race, writes by different cores to different elements of the same cache line can cause cache-line ownership transfers.

That is false sharing.

This is different from row-block decomposition. With large contiguous row blocks, different threads usually write different whole rows, so thread ownership is much more naturally separated in memory.

I therefore predict that column decomposition may suffer from false sharing near boundaries between thread-owned column regions.

However, I will not claim that false sharing is the actual reason for measured slowdown unless an experiment provides supporting evidence.

---

## 18. Experiment that could test the false-sharing hypothesis

### Prediction before experiment

The primary Task 2 experiment already provides useful evidence:

- compare row and column implementations,
- keep the arithmetic and data layout unchanged,
- profile both at `N = H`,
- compare elapsed time and available cache counters.

A stronger follow-up experiment, if permitted, would vary thread count while keeping the same grid and compare how the row and column versions scale.

If the column version degrades disproportionately as more thread boundaries are introduced, that would be consistent with the false-sharing hypothesis, although it would not prove it by itself.

Available cache counters may provide supporting evidence, but generic `cache-misses` alone cannot uniquely identify false sharing.

Therefore the conclusion must distinguish:

1. measured column-version slowdown,
2. measured counter differences,
3. the architectural mechanism of neighboring threads writing nearby row-major addresses,
4. false sharing as a supported interpretation rather than automatically proven fact.

---

# Persistent parallel regions

## 19. Prediction before experiment

I predict that keeping one persistent OpenMP parallel region around the timestep loop will usually be faster than repeatedly entering and leaving a parallel region at every timestep.

With repeated parallel regions, the program executes parallel-region setup/teardown behavior once per timestep.

With `K = 100`, that cost is repeated many times.

A persistent region can amortize parallel-region management across all timesteps.

However, correct synchronization is still required between timesteps because no thread may begin reading the new `old` grid until all writes from the preceding timestep are complete and the pointers have been swapped safely.

I expect the benefit of persistent regions to be more noticeable when each timestep performs relatively little work, because the fixed OpenMP overhead is then a larger fraction of total execution time.

For very large grids, computation and memory traffic may dominate enough that the relative benefit becomes smaller.

---

# Reduction

## 20. Prediction before experiment

For operations that require a global quantity such as a maximum residual, I predict that an OpenMP `reduction` will generally perform better and be simpler than manually protecting every update to a shared result with a `critical` section.

A reduction allows each thread to maintain a private partial result and combines those results at the end.

A `critical` approach would serialize accesses to the shared result and could create substantial contention if executed frequently.

I therefore expect reduction to provide good parallel scalability relative to a fine-grained critical-section implementation.

The reduction still requires synchronization/combination at the end of the worksharing construct, so it is not free.

---

# Task 6 functional parallelism

The assignment-wide instructions require predictions for **three specific Task 6 functional-parallelism strategies**.

The exact Task 6 strategy definitions are not included in the Task 2 text currently available.

I will **not invent their names or behavior**, because doing so would risk creating predictions for algorithms that differ from the actual assignment.

The exact three Task 6 strategy descriptions must be inserted here **before this document is frozen and before the Task 2 performance sweep begins**.

For each actual Task 6 strategy, the prediction should state in advance:

- expected opportunity for concurrent execution,
- expected synchronization overhead,
- whether work amounts are likely balanced,
- whether the strategy introduces serialization,
- whether it creates enough work to amortize OpenMP overhead,
- which strategy is expected to perform best and why,
- and what measurement would confirm or contradict that prediction.

---

# Rules for later analysis

After the experiments, I will not modify the predictions above.

Instead, results will be reported separately using:

**Prediction before experiment:**  
The expectation written in this document.

**Measurement:**  
The actual timing, MLUPS, and available performance-counter values.

**Conclusion after experiment:**  
Whether the measurements agreed with the prediction.

When a prediction is wrong, I will state that it was wrong and explain the evidence rather than editing the original prediction.
