# Deploying to Streamlit Community Cloud

This puts the app online at a public URL (`https://<your-app>.streamlit.app`) that
anyone can open, and it's free. The shape of it is simple: push the code to
GitHub, connect that repo to Streamlit Community Cloud, then share the link.

## What runs in the cloud, and what doesn't

The statistical model and the live F1 data from Jolpica-F1 work exactly as they do
locally, and so does the rest of the interface: the race picker, the real driver
and team names, the team-development panel, the charts.

The one thing that doesn't run is the local Ollama + Gemma 4 AI layer. Streamlit's
servers have no local model and limited memory, so the app notices it can't reach
a model and falls back to the statistical model on its own. That's expected, and
the app still does everything else. If you do want the AI layer in the cloud, you
can point it at a hosted open-source model instead (Groq, OpenRouter, Together).
That's covered at the end.

---

## Step 1 — Put the code on GitHub

You'll need a free GitHub account (https://github.com) and git installed. (If you
prefer a GUI, GitHub Desktop does all of this without the command line; the steps
are in the project notes.)

First create an empty repository at https://github.com/new, name it something like
`f1-predictor`, and don't tick "Add a README" since the project already has one.
Then, from the project folder (the one with `app.py` in it):

```bash
git init
git add .
git commit -m "F1 Race Predictor: initial commit"
git branch -M main
git remote add origin https://github.com/<your-username>/f1-predictor.git
git push -u origin main
```

A couple of things to know. The `.gitignore` already keeps out `.venv/`, the
caches, and your secrets, so none of that gets uploaded. And if `git push` asks
for a password, GitHub wants a Personal Access Token rather than your account
password (Settings → Developer settings → Tokens), or you can sign in once with
the GitHub CLI via `gh auth login`.

## Step 2 — Deploy on Streamlit Community Cloud

1. Go to https://share.streamlit.io and sign in with your GitHub account.
2. Click "Create app", then "Deploy a public app from GitHub".
3. Set the repository to `<your-username>/f1-predictor`, the branch to `main`, and
   the main file path to `app.py`.
4. Optionally, under Advanced settings, pin the Python version to 3.11 or 3.12.
5. Click Deploy. The first build installs everything in `requirements.txt`, which
   takes a couple of minutes. When it's done you get a public URL like
   `https://f1-predictor-yourname.streamlit.app`.

## Step 3 — Share

Send the `*.streamlit.app` link to anyone. They don't need to install anything; it
runs in their browser.

---

## Optional — turning the AI layer on in the cloud

You only need this if you want the news-and-regulation AI layer on the deployed
app. It requires an account with a hosted model provider, and most of them have a
free tier (Groq is the easiest, no credit card).

In Streamlit Cloud, open your app's Settings and go to Secrets, then paste three
lines. For Groq:

```toml
F1_AI_BASE_URL = "https://api.groq.com/openai/v1"
F1_AI_MODEL    = "llama-3.3-70b-versatile"
F1_AI_API_KEY  = "gsk_...your key..."
```

Save it, and the app restarts with the AI layer active. There are more provider
examples in `.streamlit/secrets.toml.example`. Keep the key in Streamlit secrets
and nowhere else; don't commit it to GitHub.

---

## A few practical notes

The first live load on the cloud fetches several seasons from Jolpica-F1 and can
take a minute or two; after that it's cached for an hour. If you want faster cold
starts, drop `seasons_back` in `src/config.py` to 3.

The free tier is light on RAM and CPU, but the statistical model fits comfortably.
Leave the Monte Carlo iterations at the default 20,000 there rather than pushing
them higher.

To update the live app, just push new commits to `main` and Streamlit Cloud
redeploys on its own. The dark theme lives in `.streamlit/config.toml`, so edit
that and push if you want to restyle it.
