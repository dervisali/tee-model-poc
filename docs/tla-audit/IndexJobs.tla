---- MODULE IndexJobs ----
\* Models src/custom_corpus.py: per-workspace _INDEX_JOBS record, 2-worker executor.
EXTENDS Naturals
CONSTANTS Jobs, GuardStart   \* GuardStart = TRUE models the proposed fix (check job_id when marking running)
VARIABLES rec,       \* job id currently stored in _INDEX_JOBS[ws]  (or "none")
          st,        \* status of the stored record
          pc,        \* per-job program counter
          vecOwner,  \* job whose vectors are on disk
          idxOwner   \* job whose index.json is on disk

Init == rec = "none" /\ st = "none" /\ pc = [j \in Jobs |-> "new"]
        /\ vecOwner = "none" /\ idxOwner = "none"

Submit(j) == /\ pc[j] = "new" /\ pc' = [pc EXCEPT ![j] = "queued"]
             /\ rec' = j /\ st' = "queued" /\ UNCHANGED <<vecOwner, idxOwner>>   \* replaces prior record

Start(j) == /\ pc[j] = "queued" /\ pc' = [pc EXCEPT ![j] = "vec"]
            /\ IF GuardStart /\ rec # j THEN UNCHANGED <<rec, st>> ELSE st' = "running" /\ UNCHANGED rec
            /\ UNCHANGED <<vecOwner, idxOwner>>

WriteVec(j) == /\ pc[j] = "vec" /\ pc' = [pc EXCEPT ![j] = "idx"]
               /\ vecOwner' = j /\ UNCHANGED <<rec, st, idxOwner>>

WriteIdx(j) == /\ pc[j] = "idx" /\ pc' = [pc EXCEPT ![j] = "fin"]
               /\ idxOwner' = j /\ UNCHANGED <<rec, st, vecOwner>>

Finish(j) == /\ pc[j] = "fin" /\ pc' = [pc EXCEPT ![j] = "done"]
             /\ IF rec = j THEN st' = "complete" ELSE UNCHANGED st
             /\ UNCHANGED <<rec, vecOwner, idxOwner>>

Next == \E j \in Jobs : Submit(j) \/ Start(j) \/ WriteVec(j) \/ WriteIdx(j) \/ Finish(j)

\* I1: on-disk index and vectors come from the same job once all jobs are done
Consistent == (\A j \in Jobs : pc[j] \in {"new","done"}) => vecOwner = idxOwner
\* I2: once every job is finished, the stored record must be terminal (not stuck "running")
NotStuck == (\A j \in Jobs : pc[j] \in {"new","done"}) /\ rec # "none" => st \in {"complete","error"}
Spec == Init /\ [][Next]_<<rec, st, pc, vecOwner, idxOwner>>
====
