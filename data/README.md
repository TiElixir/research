# Data

`complete_questions.json` holds the 600 MMLU questions (`cais/mmlu`, all 57 subjects, 10 to 15 per subject) used in the paper, each in four parallel forms.

| Field | Content |
|---|---|
| `question_id` | Stable ID, `MMLU-<subject>-<index>` |
| `source_dataset`, `subject` | Origin and MMLU subject |
| `question_en`, `options_en` | Original English question and options A to D |
| `correct_option` | Gold answer label |
| `question_hi`, `options_hi` | Hindi in Devanagari |
| `romanized_hindi` | `{question, options}` in romanized Hindi |
| `hinglish` | `{question, options}` in Hinglish |

How each form was produced:

- **Hindi:** machine-translated from English with `googletrans`, an unofficial Google Translate interface. Not reviewed by a person.
- **Romanized Hindi and Hinglish:** generated with Gemini 3.1 Pro. One of the authors checked every item.

The questions come from MMLU (Hendrycks et al., 2021), released under the MIT license.
