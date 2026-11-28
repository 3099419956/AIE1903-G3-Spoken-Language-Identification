# PresentaCoach frontend prototype

This folder contains the frontend prototype for the final project. It keeps the
warm paper background and restrained blue palette of the earlier language
identification demo, while extending the page into a complete practice flow:

1. Upload or select an audio recording.
2. Show the transcription and ask the user to confirm uncertain phrases.
3. Show the Audio-LLM analysis and edited speech draft.
4. Present an annotated script and a final practice report.

## Run with the team demo server

From `scripts/`:

```powershell
python demo_server.py
```

Then open `http://127.0.0.1:8765/presentacoach/`. This runs the same server and
reuses the existing `/api/predict` language-identification endpoint maintained
by the rest of the team.

## Run the frontend alone

From this folder:

```powershell
python serve.py --open
```

Then open `http://127.0.0.1:8080`. The page also works with
`python -m http.server 8080`; `serve.py` is only a small convenience launcher.

For presentation review, open a specific stage directly:

```text
http://127.0.0.1:8080/?screen=home
http://127.0.0.1:8080/?screen=studio
http://127.0.0.1:8080/?screen=confirm
http://127.0.0.1:8080/?screen=editor
http://127.0.0.1:8080/?screen=report
```

## Audio-LLM integration

The prototype currently runs in mock mode through `config.js`. No API key is
stored in the browser. To connect the real backend:

1. Set `mockMode` to `false`.
2. Keep `lidEndpoint` as `/api/predict` when using the group demo server.
3. Implement the Audio-LLM bridge and set `coachEndpoint` to its path.

For a one-off live check without editing the file, open
`http://127.0.0.1:8765/presentacoach/?live=1`. The sample button then fetches
the English clip through the team's existing `/sample-audio/eng` endpoint.

The existing language-identification request is `multipart/form-data` with:

- `audio`: the practice recording
- `topic`: presentation topic
- `audience`: target audience
- `duration`: planned duration
- `outline`: optional outline or slide text

The optional coach request is JSON and includes the LID result plus presentation
metadata. The backend should call the Audio-LLM API and return structured JSON
containing the confirmed transcript, uncertain phrases, delivery observations,
annotated script, and report metrics. The API key must remain on the server.

## Languages

The language selector in the top bar supports:

- Simplified Chinese
- Traditional Chinese
- English

The choice is saved in `localStorage`, so it remains active after the page is
reloaded. UI labels, placeholders, dynamic page titles, and demo toasts are
translated. English sample speaking content is intentionally left in English.
