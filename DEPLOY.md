# Get a link to share on WhatsApp (same app, runs online)

You’ll get **one link** you can send to anyone on WhatsApp. They open it on mobile or desktop — same app as on your computer. **No GitHub needed** for Option A.

---

## Option A: No GitHub — deploy from your Mac (Railway)

You only need a **Railway account** (free, sign up with email). No GitHub.

### 1. Create a Railway account

- Go to **https://railway.app**
- Click **Login** → **Sign up with Email** (or Google)
- Verify your email if asked

### 2. Install Railway on your Mac

Open **Terminal** and run:

```bash
brew install railway
```

(If you don’t have Homebrew: https://brew.sh — or use: `npm install -g @railway/cli`)

### 3. Deploy your project from your computer

In Terminal:

```bash
cd /Users/sudeepterode/spam
railway login
```

A browser window opens — log in with your Railway account. Then:

```bash
railway init
```

- Choose **Create new project**
- Name it e.g. **spam-detector** (or leave default)

Then:

```bash
railway up
```

Wait a few minutes. Railway will install packages, train the model, and start the app.

### 4. Get your link

- Go to **https://railway.app/dashboard**
- Open your project (**spam-detector**)
- Click your **service**
- Open the **Settings** tab → **Networking** → **Generate Domain**
- Copy the URL (e.g. **https://spam-detector-production-xxxx.up.railway.app**)

### 5. Share on WhatsApp

- Send that link to a friend (or yourself) on WhatsApp
- They tap it → opens in Chrome/Safari on phone or computer
- Same app: paste message, tap **Classify**

---

## Option B: With GitHub (Render)

If you later create a GitHub account, you can use Render instead:

1. **GitHub:** Sign up at https://github.com/join, create a new repo (e.g. `spam-detector`).
2. **Push your code** (in Terminal):

   ```bash
   cd /Users/sudeepterode/spam
   git init
   git add .
   git commit -m "Spam detector"
   git branch -M main
   git remote add origin https://github.com/YOUR_USERNAME/spam-detector.git
   git push -u origin main
   ```

3. **Render:** Go to https://render.com, sign up with GitHub, **New +** → **Web Service**, select your repo.
4. Use **Build:** `pip install -r requirements.txt`, **Start:** `python train_model.py && gunicorn app:app -b 0.0.0.0:$PORT`.
5. After deploy, copy the URL Render gives you and share it on WhatsApp.

---

## Notes

- **Free tiers** may sleep after some idle time; first open after that can take ~30 seconds.
- **Same app** — same code, same UI; only the URL is public so it works from anywhere.
