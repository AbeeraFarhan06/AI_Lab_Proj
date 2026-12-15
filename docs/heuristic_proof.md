# Route heuristic proof

Abeera Farhan (458060) | Maryam Fatima (486678) | Syeda Hania Batool (462945)

The deterministic search state contains position, delivered stop IDs, remaining toll money, and fragile health. Each transition charges its destination terrain and any careful-movement surcharge. Tolls constrain which routes are feasible. The goal requires every parcel delivered.

Let `c_min` be the cheapest terrain entry cost. For each delivery cell `p_i`, define its premium `q_i = c(p_i) - c_min`. A relaxed map lowers entry costs at all delivery cells to `c_min`, keeps legal terrain, and ignores toll budgets, damage and delivery order. Let `d(x,y)` be the shortest directed entry cost from x to y on this map. Reverse Dijkstra from each stop computes these distances.

For undelivered indices U, minimize the sum of relaxed costs over every permutation of U, starting at x. Equivalently, the recurrence tries each next stop i, adds `d(x,p_i)`, and minimizes the continuation over the smaller set. The empty-set value is zero. With k parcels the recurrence stores O(k·2^k) terminal-and-subset values and takes O(k²·2^k) time. Reverse searches store O(kV) distances for V cells. Each search visits at most four edges per cell and uses a heap.

To bound the cost of any feasible route, split it at the first actual delivery of each remaining parcel. Each part costs at least its directed relaxed distance. The sum for the actual delivery order is at least the minimum over permutations. Every delivery requires entering a distinct stop cell, and the relaxation removed that cell's premium at that entry. Adding these premiums once gives a terrain lower bound even when the route crosses another stop before delivery there is permitted. A parcel delivered during initialization is already absent from U.

Before fragile delivery, let `Q(x)` be the minimum number of rough entries from x to the fragile stop over legal terrain. A reverse 0–1 search charges 1 for entering rough terrain and 0 otherwise. If health H is positive and normal rough entry causes damage D, at most `floor((H - 1) / D)` such entries can go unprotected. At least `max(0, Q(x) - floor((H - 1) / D))` careful moves are necessary. Multiplying by the careful surcharge bounds protection cost. After delivery the term is zero.

The sum is admissible because the two lower bounds apply to separate components of movement cost. Tolls or ordering can invalidate a route but cannot decrease its terrain or protection charge. A fog estimate applies to its current provisional map.

For consistency, prefix a relaxed covering walk from a legal successor with the current relaxed edge. The minimum relaxed covering walk from the predecessor cannot cost more. When delivering a stop, the actual edge includes the stop premium removed from the successor's estimate. If the agent enters a stop without delivering, its premium stays in both estimates.

For the protection term, `Q(x) ≤ r + Q(x')`, where r indicates whether the current entry is rough. A normal rough entry decreases the allowance for unprotected entries by one. It therefore cannot lower the required protection count on any surviving transition. A careful rough entry can decrease that count by at most one and pays the surcharge. An intact arrival uses Q=0 at the fragile stop. These inequalities combine with the terrain bound on the fixed planning graph. Terminal broken states are discarded in search.

Nearest and farthest Manhattan distances scaled by the cheapest terrain cost are baseline estimates. The MST baseline uses the nearest connection plus a Manhattan spanning tree. The protection ablation keeps the terrain lower bound. Multiplying the full estimate above one in weighted A* can overestimate. The seeded empirical checks on the full city provide a separate test of the consistency inequalities.
