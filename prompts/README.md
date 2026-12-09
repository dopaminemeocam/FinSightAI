# LLM prompts

Every prompt sent to an LLM is a plain UTF-8 text file here and is loaded with `utils.prompts.load_prompt()`.
Edit the file to change the prompt; the code is not touched.

| File | Used by | Role |
|---|---|---|
| `step8_table_system.txt` | `steps/step8_postprocess.py` | system prompt: correct OCR errors in table text cells |
| `step8_outside_system.txt` | `steps/step8_postprocess.py` | system prompt: correct OCR errors in text outside the tables |
| `step8_vision_note.txt` | `steps/step8_postprocess.py` | added to the user message when the image is also sent (vision models) |
| `step10_rows_system.txt` | `steps/step10_llm_cleanup.py` | system prompt: split ambiguous merged rows (optional step 10, LLM mode) |
| `step10_vision_system.txt` | `steps/step10_vision.py` | system prompt: read a table image (optional step 10, vision mode) |
| `step10_vision_user.txt` | `steps/step10_vision.py` | user message template (`{statement}`, `{title}`, `{hint}`) |

Step 8 also sends one user message per chunk of 40 cells / lines, built in code: one JSON object per line
(`{"id", "row", "col", "text"}` for cells, `{"id", "text"}` for outside lines), followed by
`step8_vision_note.txt` when the image is attached.
