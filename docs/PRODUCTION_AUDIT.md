# Production Audit

## Deployment status

The repository is ready for controlled local review when a checkpoint produced
by `backend/train.py` is present alongside its SHA-256 digest. Training fails
closed when actor-disjoint held-out metrics do not meet the quality gates.

## Product label contract

The UI reports four social-facing RAVDESS proxy states:

- `Bored` ← neutral/calm
- `Engaged` ← happy
- `Uncomfortable` ← sad/angry/fearful/disgust
- `Interested` ← surprised

RAVDESS does not contain ground-truth boredom, engagement, or intent
annotations. The labels are suitable for this demonstration, not for clinical
or semantic conclusions about a person.

## Verified data provenance

- The extracted dataset contains 8,280 frame-level observations from 23 actors.
- Development actors 1–21 enter actor-disjoint cross-validation.
- Actors 23–24 are held out exactly once for final evaluation.
- Training rejects missing sources, synthetic provenance, degenerate features,
  and actor overlap.

## Quality gates

Training saves `backend/affect_model.pth` only when every gate passes:

- mean cross-validation macro F1 ≥ 0.50
- worst cross-validation fold macro F1 ≥ 0.35
- held-out macro F1 ≥ 0.53
- held-out macro recall ≥ 0.55
- every held-out class recall ≥ 0.35

## Security hardening

- Bearer authentication via matching `API_AUTH_TOKEN` / `VITE_API_TOKEN`
- Local-only shared token loaded from ignored environment files
- Request-body limits and bounded media decoding
- TTL/LRU session storage and a bounded inference queue
- SHA-256 verification for model and face-landmarker artifacts
- Localhost binding by default

## Local run

```powershell
backend\run.bat
frontend\run.bat
```

Vite reads environment variables at startup. Restart it after changing
`VITE_API_TOKEN`.
