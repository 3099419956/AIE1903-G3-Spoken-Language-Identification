# PresentaCoach frontend integration

The final-project frontend lives in `scripts/presentacoach/`. The existing LID
demo remains at `/`, while `demo_server.py` serves PresentaCoach at
`/presentacoach/`.

## Shared integration contract

The frontend and backend share these stable points:

| Item | Contract |
|------|----------|
| Page route | `/presentacoach/` |
| Existing LID endpoint | `POST /api/predict` |
| Upload format | `multipart/form-data` with `audio` and `source` |
| Optional coach endpoint | Configured through `coachEndpoint` in `config.js` |
| Language state | `zh-Hans`, `zh-Hant`, `en` |
| Browser secret handling | API keys stay on the server; never place them in frontend files |

The current `/api/predict` response is kept as the source of language evidence.
When the Audio-LLM bridge is available, it should be added as a separate
endpoint instead of changing the meaning of `/api/predict`.

## Working with teammates

1. Fetch and integrate the latest `origin/main` before starting frontend work.
2. Keep one frontend source under `scripts/presentacoach/`; do not copy it into
   another folder for individual experiments.
3. Change the API contract in one branch and update both the backend handler and
   `docs/FRONTEND.md` in the same pull request.
4. Run the checks below before opening a pull request:

```powershell
python -m unittest discover -s tests -p "test_presentacoach_static.py" -v
node --check scripts/presentacoach/app.js
node --check scripts/presentacoach/i18n.js
```

5. Open `http://127.0.0.1:8765/presentacoach/` after starting
   `python scripts/demo_server.py` and verify the full demo path:
   `home -> studio -> confirm -> editor -> report`.
6. Test all three languages and reload the page once to confirm persistence.

The GitHub workflow `.github/workflows/frontend-check.yml` runs the static checks
whenever the frontend or its server integration changes.
