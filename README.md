# Spider-Sense 🕷️

An interactive Streamlit data-science/cybersecurity dashboard inspired by Spider-Man's ability to notice unusual signals.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app starts with synthetic demo network data. You can upload a CSV with:

- timestamp
- source_ip
- destination_ip
- requests
- failed_logins
- data_transfer_gb

The core model is Isolation Forest anomaly detection.

## Pages

- Dashboard
- Upload Data
- Anomaly Detection
- Investigation
- IP Analysis
- Risk Timeline
- About
