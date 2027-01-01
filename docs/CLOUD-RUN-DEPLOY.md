# Deploying PATHFINDER to Google Cloud Run (Public Incognito-Ready URL)

PATHFINDER ships as a single self-contained Node 24 Docker image (`Dockerfile`) serving:
- The built Vite React + Three.js 3D HQ Command & Mobile Field PWA (`/`, `/field`)
- Live WebSocket Swarm Rooms (`/ws?mission=...`)
- Server-side Gemini API endpoints (`/api/missions/:id/*`) — keeping `GEMINI_API_KEY` 100% server-side and minting short-lived Ephemeral Tokens for WebRTC Live sessions

## 1. Set Up a Dedicated Hackathon Google Cloud Project
Per the official Builder Guide, isolate hackathon quota from any production/Antigravity workspace:
```powershell
gcloud config set project YOUR_HACKATHON_PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com secretmanager.googleapis.com
```

## 2. Store `GEMINI_API_KEY` in Secret Manager (Never in Git)
```powershell
# Paste your dedicated hackathon AI Studio key safely without logging it to disk
$key = Read-Host -AsSecureString "Enter GEMINI_API_KEY"
$plain = [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($key))
$plain | gcloud secrets create pathfinder-gemini-key --data-file=-
```

## 3. Deploy to Cloud Run (Single Sticky Swarm Room + WebSockets + Zero Cold-Start)
> **Important:** `--max-instances 1 --concurrency 250` keeps all connected HQ browsers and QR-paired Field Phones inside the exact same live WebSocket swarm room without cross-instance split-brain. `--timeout 3600` sets the Cloud Run WebSocket session limit to 1 full hour (3600s), and `PATHFINDER_MAX_DAILY_GEMINI_CALLS=1200` enforces the global UTC daily Gemini API call budget guard so public hackathon judging cannot exhaust quota before January 18, 2027.
```powershell
gcloud run deploy pathfinder `
  --source . `
  --region us-west1 `
  --allow-unauthenticated `
  --min-instances 1 `
  --max-instances 1 `
  --concurrency 250 `
  --memory 1Gi `
  --timeout 3600 `
  --set-env-vars "PATHFINDER_MAX_DAILY_GEMINI_CALLS=1200" `
  --set-secrets "GEMINI_API_KEY=pathfinder-gemini-key:latest"
```

## 4. Verify Before Submitting (Incognito Checklist)
1. Open the Cloud Run `https://...run.app` URL in an **incognito browser window** (`0` login prompts, `0` paywalls).
2. Confirm `/api/status` returns `"geminiConfigured": true` along with `dailyGeminiCallsUsed` and `dailyGeminiCallsLimit: 1200`.
3. Test 1 live witness intake (`gemini-4-carbon`), 1 decoy + 1 verified clue (`gemini-decision-2`), 1 Starlink Ridge Relay optimization, and 1 QR scan onto a real smartphone (`/field`).
4. Keep the service online through **January 18, 2027** for asynchronous judging.
