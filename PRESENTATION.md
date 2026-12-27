# Guftagu live demonstration

## Before presenting

Run ./start-controlled.sh for the main experiment at http://127.0.0.1:7863. Run ./start-demo.sh for the conversation experiment in the extracted release and open http://127.0.0.1:7862. Confirm guftagu-v4 in the composer. Load the model and try one question before presenting. Keep Report.pdf and evidence/ open. If the laptop is busy, close unrelated heavy jobs first. The included transcripts and screenshots document prior runs and must be labeled as recorded examples if shown.

## First minute · training

Show page 1. The team reused its Assignment 1 Urdu collection and mixed in English Wikipedia. Explain why replay matters. Use page 2 to compare equal CPT token budgets and equal SFT supervision. Point to both training and validation curves.

## Second minute · evidence

Use page 3 to compare C70 and C80 on Urdu and English. The mixture was selected on validation scores. Show page 4 and explain the difference between the two matched SFT runs. Read the paired interval. The official Instruct baseline has its own training history. A related model scored the answers automatically and can miss errors.

## Third minute · chat

On the controlled model, ask “What is the capital of Pakistan?” and then try the Urdu equivalent. Show the answer even if it fails. Switch to the conversation model. Use New chat before each independent question. Enter “ہیلو، آپ کیسے ہیں؟” and “Aap kaise hain?” in separate chats. Then ask “How many sides does a pentagon have?” Try a paraphrase suggested by the audience. Read what the model actually generates. Follow-ups reuse conversation history until the context limit is reached.

## Fourth minute · limitations

Use page 5. The live demo received additional conversation training beyond F. Explain how the best development pass was selected and how further training hurt. See evidence/translation-review.md for the 20 sentence translations that failed the meaning check. Show the recorded Roman Urdu capital question in evidence/regressions.json. A successful greeting does not establish factual accuracy, translation quality or reliable multi-turn memory.
