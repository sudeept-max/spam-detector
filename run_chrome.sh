#!/bin/bash
# Start the spam detector app and open it in Chrome

cd "$(dirname "$0")"

# Use venv if it exists
if [ -d "venv" ]; then
  source venv/bin/activate
fi

# Kill Flask when script exits
cleanup() { kill $PID 2>/dev/null; exit 0; }
trap cleanup INT TERM

# Start Flask in background
python app.py &
PID=$!

# Wait for server to be ready
sleep 2

# Open Chrome (macOS)
if [[ "$OSTYPE" == "darwin"* ]]; then
  open -a "Google Chrome" "http://127.0.0.1:5000" 2>/dev/null || open "http://127.0.0.1:5000"
# Linux with Chrome
elif command -v google-chrome &>/dev/null; then
  google-chrome "http://127.0.0.1:5000" &>/dev/null &
elif command -v chromium-browser &>/dev/null; then
  chromium-browser "http://127.0.0.1:5000" &>/dev/null &
else
  echo "Open in your browser: http://127.0.0.1:5000"
fi

echo "Spam Detector running at http://127.0.0.1:5000"
echo "Press Ctrl+C to stop the server."
wait $PID
