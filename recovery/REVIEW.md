# Conversation scoring notes

An AI assistant reviewed the generated replies against extra-probes.tsv. There was no independent human grading. Order is Urdu, Roman Urdu, English. Each group has four cases. One point requires the requested meaning and script, including a returned greeting if explicitly required. A full declarative sentence giving the right age counts. An invitation to ask a question fails a request about well-being. We required an explicit invitation for permission requests. Fluency alone earns no points.

| Pass | Urdu | Roman Urdu | English | Total |
|---|---|---|---|---|
| Initial | 0000 | 0001 | 1101 | 4 |
| 1 | 1010 | 1001 | 1011 | 7 |
| 2 | 1010 | 1101 | 1011 | 8 |
| 3 | 0010 | 1101 | 1011 | 7 |
| Fresh checks on pass 2 | 1010 | 0101 | 1011 | 7 |

Pass 2 won before the fresh checks. The second Urdu and English development questions asked for a greeting as well as a reply. Answers giving only well-being fell short. The Roman Urdu “Kya baat hai?” response was ambiguous for a permission request. The first English permission answer assumed a choice of questions. Both received zero.

The fresh set is the first 12 entries of checks.json. The remaining 18 are previously known probes, including the reported Urdu greeting. Reusing task families and generating many examples from templates favors familiar patterns. This review supports a narrow claim about greetings, permission requests and age extraction. It does not estimate general conversational ability.
