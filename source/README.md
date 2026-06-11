# Pancreas Imaging + LLM Demo

Flask-based demo project for pancreas CT workflow, including image upload/view, segmentation-related processing, probability inference pipeline, and LLM-assisted report/chat features.

## Features

- Multi-user data isolation and patient record management
- Medical image upload and slice generation flow
- Segmentation/label processing pipeline integration
- Probability inference pipeline integration (`pmodel_pipeline.py`)
- LLM-powered report/chat capability

## Tech Stack

- Python 3.11+
- Flask
- NumPy / Pandas / Matplotlib
- PIL (Pillow)
- Optional imaging dependencies (e.g. SimpleITK)

## Quick Start

1. Create and activate a Python virtual environment.
2. Install dependencies used by `app.py`.
3. Create a local env file based on your own keys/config:
   - `API.env` (not committed)
4. Run:

```bash
py app.py
```

## Project Structure (Core)

- `app.py`: main Flask entry
- `ct_saver.py`: image slicing utilities
- `label_generation.py`: label generation / processing
- `pmodel_pipeline.py`: probability inference pipeline
- `llm/llm_client.py`: LLM API client
- `templates/`: Jinja2 templates
- `static/`: frontend static assets

## Security & Privacy

Sensitive/runtime files are excluded from git:

- `API.env`
- `uploads/`
- `user_data/`
- local runtime json files

Please do not commit patient data, credentials, or private keys.

## License

MIT License. See `LICENSE`.
