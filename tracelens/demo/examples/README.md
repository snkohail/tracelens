# Synthetic example submissions

Both examples were written by the authors for the demonstration. They contain no student data.

- `thorough_dialogue_full_validation/`: a ChatGPT web export with conceptual questions, validation seeking, testing and edge-case talk, a challenge to the assistant and a refinement; the PHP implements all eight checks.
- `minimal_dialogue_partial_validation/`: a pasted transcript with `Student:` / `ChatGPT:` markers, three short code-request turns; the PHP computes the cost but validates almost nothing.

Layout of an example folder: one conversation file (`conversation.txt`) and the submitted code files (`.php`, `.html`).
