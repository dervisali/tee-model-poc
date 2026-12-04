---- MODULE SimSession ----
\* Models web/main.py SIM_SESSIONS: /simulasyon/answer and /simulasyon/next.
EXTENDS Naturals
CONSTANTS Target, Guarded   \* Target = SIM_SESSION_SIZE (5); Guarded = TRUE models the proposed fix
VARIABLES idx, answers      \* current_index, len(session["answers"])

TypeOK == idx \in 0..(Target-1) /\ answers \in 0..Target

Init == idx = 0 /\ answers = 0

\* answers.append only if len(answers) == current_index (main.py ~L1023)
Answer == /\ answers = idx /\ answers < Target
          /\ answers' = answers + 1 /\ UNCHANGED idx

\* current code: no guard that the current question was answered
Next_ == /\ answers < Target
         /\ (Guarded => answers > idx)
         /\ idx' = IF idx + 1 < Target - 1 THEN idx + 1 ELSE Target - 1
         /\ UNCHANGED answers

Next == Answer \/ Next_

\* Safety: the cursor never runs ahead of answers, otherwise Answer is disabled forever
Aligned == idx <= answers
\* Deadlock / stuck state: not complete and Answer can never fire again
Stuck == answers < Target /\ answers < idx
Spec == Init /\ [][Next]_<<idx, answers>>
====
