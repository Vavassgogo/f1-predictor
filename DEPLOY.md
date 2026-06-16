# Deploying to Streamlit Community Cloud

This makes the app available worldwide at a public URL
(`https://<your-app>.streamlit.app`) that you can share. It is free.

The flow is: **push the code to GitHub → connect the repo to Streamlit Community
Cloud → share the URL.**

---

## What runs in the cloud (and what doesn't)

- ✅ **Statistical model + live F1 data** (Jolpica-F1) run normally.
- ✅ **Race picker, names/teams, team-development, charts** all work.
- ⚠️ **The local Ollama + Gemma 4 AI layer does NOT run on Streamlit Cloud** —
  there is no local model server and limited RAM. The app detects this and
  degrades to the statistical model automatically. This is expected and the app
  remains fully functional.
- 🔌 **Optional:** to enable the AI layer in the cloud, point it at a *hosted*
  open-source endpoint (OpenRouter / Groq / Together) via Streamlit secrets — see
  the last section.

---

## Step 1 — Put the code on GitHub

You need a free GitHub account (https://github.com) and git installed.

From the project folder (the one containing `app.py`):

```bash
git init
git add .
git commit -m "F1 Race Predictor — initial commit"
git branch -M main
# Create an EMPTY repo on github.com first (no README/license), then:
git remote add origin https://github.com/<your-username>/f1-predictor.git
git push -u origin main
```

Notes:
- Create the empty repo at https://github.com/new (name it e.g. `f1-predictor`).
  Don't tick "Add a README" — the project already has one.
- `.gitignore` already excludes `.venv/`, caches, and **secrets** — those won't
  be uploaded.
- If `git push` asks for credentials, use a GitHub **Personal Access Token** as
  the password (GitHub → Settings → Developer settings → Tokens), or install the
  GitHub CLI (`gh auth login`).

## Step 2 — Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in **with your GitHub account**.
2. Click **"Create app"** → **"Deploy a public app from GitHub"**.
3. Fill in:
   - **Repository:** `<your-username>/f1-predictor`
   - **Branch:** `main`
   - **Main file path:** `app.py`
4. (Optional) Under **Advanced settings**, set **Python version** to `3.11` or
   `3.12`.
5. Click **Deploy**. The first build installs `requirements.txt` (a couple of
   minutes). When it finishes you get a public URL like
   `https://f1-predictor-yourname.streamlit.app` — share that with your friends.

## Step 3 — Share

Send the `*.streamlit.app` URL to anyone. No install needed on their side; it
runs in their browser.

---

## Optional — enable the AI layer in the cloud

Only needed if you want the news/regulation AI layer on the deployed app. You'll
need an account with a hosted open-source model provider (most have free tiers).

1. In Streamlit Cloud: **your app → Settings → Secrets**.
2. Paste three lines (example for OpenRouter):

   ```toml
   F1_AI_BASE_URL = "https://openrouter.ai/api/v1"
   F1_AI_MODEL    = "google/gemma-2-9b-it"
   F1_AI_API_KEY  = "sk-or-...your key..."
   ```

3. Save — the app restarts and the AI layer activates. See
   `.streamlit/secrets.toml.example` for more provider examples.

Keep keys in Streamlit secrets only — never commit them to GitHub.

---

## Notes and limits

- **Cold start:** the first live load fetches several seasons from Jolpica-F1 and
  can take ~1–2 minutes; results are cached for an hour after that. To speed up
  cold starts, lower `seasons_back` in `src/config.py` (e.g. to 3).
- **Resources:** the free tier has limited RAM/CPU; the statistical model fits
  comfortably. Keep Monte Carlo iterations at the default (20,000) on the free
  tier.
- **Updating the app:** push new commits to `main` and Streamlit Cloud
  redeploys automatically.
- **Custom theme:** `.streamlit/config.toml` controls the dark theme; edit it and
  push to restyle.
