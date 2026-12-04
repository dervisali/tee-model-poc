---
name: state-machine-tla-audit
description: Use when auditing a codebase's architecture for hidden or fragile state logic, hardening order/payment/refund/sync/workflow lifecycles, investigating race conditions, invalid state transitions, duplicate-event or out-of-order-event bugs, scattered boolean flags or nullable-timestamp status proxies, or preparing legacy code for AI-driven rewrites with formal TLA+ verification.
---

# State Machine & TLA+ Formal Verification Audit

Perform an architectural audit inspired by Tobi Lütke's verification-first engineering methodology: replace fragile implicit abstractions with explicit, formally verified state rules.

Works in any repository: scope it to the current repo, a service directory, or a path the user names.

## Execution Workflow

### Phase 1: Codebase Discovery (Explicit & Implicit State Machines)
Scan the target codebase (or specified directory/service) to inventory every stateful entity and workflow.

1. **Locate Explicit State Machines:**
   - Search for `enum` types, state/status constants, finite state machine (FSM) libraries, workflow engines, database `status` / `state` columns, and event/message handlers (e.g., Kafka/MQTT consumers, webhook processors).
2. **Uncover Implicit State Machines (High-Bug-Density Targets):**
   - Hunt for **scattered boolean flags** (`is_paid`, `is_cancelled`, `retry_attempted`, `sync_pending`) whose combinations represent hidden states.
   - Hunt for **nullable timestamp/ID columns** used as state proxies (`processed_at != null`, `refund_id == null`).
   - Trace **nested conditionals (`if/else`, `switch`)** and multi-step async callbacks/retries where execution order mutates shared state.
   - Identify **concurrent entry points** (API endpoints, background workers, queue consumers, cron jobs) that mutate the same entity.

### Phase 2: State Graph Reconstruction
For each discovered state machine (prioritizing high-risk domains like payments, orders, inventory, sync queues, or auth):
1. List all **States** (including implicit combinations of flags/nulls).
2. List all **Events / Transitions** (trigger, guard conditions, side effects, and target state).
3. Define **System Invariants** (properties that must *always* hold true—e.g., "An order cannot transition from `CANCELLED` to `CAPTURED`", "Total refunded amount never exceeds captured amount", "Idempotent duplicate events do not double-execute side effects").

### Phase 3: TLA+ Modeling & Verification
For the top critical state machines (or all discovered machines if scope allows):
1. Generate a clean **TLA+ specification** (`.tla` + `.cfg`) modeling:
   - State variables and initial predicate (`Init`).
   - Next-state actions (`Next`) covering normal flows, concurrent interleavings, retries, timeouts, and out-of-order events.
   - Temporal and safety invariants (`TypeOK`, domain invariants, deadlock freedom).
2. **Model Check / Trace Analysis:**
   - If the TLC model checker (`tlc` or `java -cp tla2tools.jar tlc2.TLC`) is installed in the environment, run TLC against the `.tla` model and capture exact counterexample traces.
   - If TLC is not installed locally, perform systematic symbolic state-space exploration across all state × event pairs, concurrent race interleavings, and crash/retry boundaries, and save the `.tla` and `.cfg` files in `docs/tla-audit/` so TLC can be executed immediately. State clearly in the report that the model was NOT machine-checked.

### Phase 4: Architectural Simplification & Linting Rules
Identify where human-oriented abstractions obscure state rules:
- Flag indirection layers (deep inheritance, magic decorators, hidden middleware mutations) that prevent static reasoning about state transitions.
- Propose **deterministic guardrails**: explicit state transition tables, database constraints/enums, and custom linter rules that enforce legal transitions at compile/lint time.

---

## Output Report Format

Present the final findings in Markdown using the exact structure below (and save a copy to `docs/tla-audit/REPORT.md` if file writes are permitted):

### 1. Executive Summary
- Total state machines discovered (**Explicit** vs. **Implicit**).
- Critical invariants violated / high-severity race conditions or impossible states found.

### 2. State Machine Inventory
| Entity / Workflow | Type (Explicit / Implicit) | Source Files | State Variables / Flags | Risk Level |
| :--- | :--- | :--- | :--- | :--- |

### 3. Discovered Bugs & Invariant Violations (TLA+ Counterexamples)
For each bug or edge case found:
- **Bug ID & Title**
- **Affected State Machine & Files**
- **Violation Type:** (e.g., Race Condition, Invalid Transition, Unhandled Out-of-Order Event, Deadlock / Stuck State, Flag Desync)
- **Counterexample Trace:** Step-by-step sequence of concurrent/sequential events that breaks the invariant (`State A -> Event X + Event Y -> Illegal State Z`).
- **Fix:** Concrete state guard, idempotency key, or transition constraint.

### 4. Generated TLA+ Specifications
- Include the complete `.tla` and `.cfg` blocks for the highest-risk state machine(s).

### 5. Rule-Over-Abstraction Recommendations
- Concrete refactors to collapse scattered boolean flags into a single explicit state enum/table, plus recommended static analysis or linter rules.
