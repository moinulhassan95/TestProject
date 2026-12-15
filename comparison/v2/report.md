# Support ticket evaluation

Provider **openai** · Model **gpt-4.1-mini** · Prompt **v2**

3 tickets processed · 3 valid · 0 invalid

Removed Markdown fences from 0 responses. Invalid outputs count as misses on every metric.

| Metric | Score |
|---|---:|
| Category accuracy | 100.0% |
| Priority accuracy | 66.7% |
| Sentiment accuracy | 66.7% |
| Exact match rate | 33.3% |

## Ticket results

| Ticket | Result | Errors |
|---|---|---|
| T-1001 | Fail | priority mismatch |
| T-1002 | Pass | — |
| T-1003 | Fail | sentiment mismatch |

## Error analysis

- priority mismatch (1)
- sentiment mismatch (1)

## Next improvements

- Define priority thresholds for blocked funds, access issues and routine requests.
- Check whether neutral descriptions and explicit complaints stay distinct across repeated runs.
- Extend the payment and verification checks to cases where the cause of the hold is unclear.
