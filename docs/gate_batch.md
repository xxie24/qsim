# How gate batching works

Gate batching lets the CPU apply several gates to the same data while it
is still in cache. A **tile** is a piece of the simulator's array. A
**batch** is a sequence of gates that can run independently on each tile.

The simulator's array, called the **state vector**, stores one complex
number (an **amplitude**) per possible bit string. In single precision,
each amplitude takes 8 bytes.

The CPU runner typically uses 18 qubits per tile (`-l 18`). At 8 bytes
per amplitude, a tile occupies **2 MiB** (2¹⁸ × 8 bytes). The aim is to
keep the tile in the CPU's L2 cache while applying the batch.

## Start with three qubits

Three qubits give eight amplitudes. Write each index as `q2 q1 q0`, with
q0 on the right.

For illustration, split the array into two tiles. The leftmost bit
selects the tile. The other two give the offset within it.

```text
                    offset
              00   01   10   11
tile 0        000  001  010  011
tile 1        100  101  110  111
```

A **target** is a qubit a gate acts on. A Hadamard gate on q0 mixes
pairs of amplitudes whose indices differ only in the last bit. Both
members of each pair are in the same tile. Compare that with q2.

```text
Target q0                       Target q2

000 ↔ 001    010 ↔ 011          000  001  010  011    tile 0
                                 ↕    ↕    ↕    ↕
100 ↔ 101    110 ↔ 111          100  101  110  111    tile 1
```

A gate on q1 also stays within a tile. We can therefore batch gates A on
q0 and B on q1. Each tile still sees A before B.

```text
Gate by gate     A(tile 0) → A(tile 1) → B(tile 0) → B(tile 1)
Batched          A(tile 0) → B(tile 0) → A(tile 1) → B(tile 1)
                 └── reuse tile 0 ──┘   └── reuse tile 1 ──┘
```

## Why tiles work well with OpenMP

At 30 qubits, the 8 GiB state spans 4,096 tiles of 2 MiB each. OpenMP
assigns one tile at a time to each available worker thread. A worker
finishes the whole batch on its tile before taking another.

```text
Thread 0    tile 0 [ A → B ]    tile 3 [ A → B ]
Thread 1    tile 1 [ A → B ]    tile 2 [ A → B ]
```

Workers update separate amplitudes, so a thread can start B without
waiting for other threads to finish A. They synchronize at the end of
the batch.

On CPUs with a private L2 per core, threads running on separate cores
can each reuse their tile in that core's cache. When several threads
share an L2, their tiles compete for space. A smaller tile may work better.

## How can we run a gate on q2?

The [runner](../lib/gate_batch_runner.h) can change which index bit holds
each circuit wire. These wires are **logical qubits**. The index bits are
**physical positions**. Their correspondence is the **layout**.

Suppose the next batch needs q2 and can spare q1. Exchange their positions
and rearrange the stored amplitudes to match. The labels below always
identify the original logical bit strings.

```text
                    Before                     After
index bits         q2 | q1 q0                q1 | q2 q0

tile 0          000  001  010  011        000  001  100  101
tile 1          100  101  110  111        010  011  110  111
```

Now `000` and `100` are in the same tile. A gate on q2 can mix them locally.
The represented quantum state is unchanged by this rearrangement.
[Swapping positions](../lib/qubit_swap.h) can touch the entire array, so
the runner keeps the new layout for the next batch.

## Which gates should run together?

Suppose C needs the results of A and B. Start at C and trace the arrows
backward. The qubits needed by C and its unfinished prerequisites form
its **backward causal cone**.

```text
     q1    q2             q3    q4
       ╲  ╱                 ╲  ╱
        A                    B
          ╲                ╱
            ╲ q2      q3 ╱
              ╲        ╱
                ↘    ↙
                   C
```

C acts on just q2 and q3, but running all three gates together requires
four qubits. With only three slots available, the runner could execute A
first. Then C no longer needs A's history, so B and C fit together on
q2, q3 and q4.

The [planner](../lib/gate_batch_planner.h) packs cones that fit together,
favoring batches that run more gates with fewer qubit swaps.

## How the runner executes a batch

The [builder](../lib/gate_batch_builder.h) translates logical qubits into
physical positions and fuses compatible gates into a single operation.
The [CPU backend](../lib/gate_batch_backend_cpu.h) applies the resulting
sequence to each tile.

The runner repeats planning and execution up to each measurement or
requested observation. If the whole state fits in one tile, it skips
planning and placement.

[Try the command-line example](usage.md#qsim_gate_batch-usage).
