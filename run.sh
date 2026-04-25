#!/bin/bash

# Define colors for easier reading
GREEN='\033[0;32m'
BLUE='\033[0;34m'
RED='\033[0;31m'
NC='\033[0m' # No Color

echo -e "${BLUE}======================================${NC}"
echo -e "${BLUE}    Starting BartBot AI Ecosystem    ${NC}"
echo -e "${BLUE}======================================${NC}\n"

# 1. Start the Backend (Custom PyTorch Brain)
echo -e "${GREEN}[Backend]${NC} Entering backend directory..."
cd backend || exit

if [ -d "venv" ]; then
    source venv/bin/activate
else
    echo -e "${RED}[Error] Backend 'venv' not found. Please create it first.${NC}"
    exit 1
fi

echo -e "${GREEN}[Backend]${NC} Launching FastAPI server on port 8000..."
# We run this in the background (&)
uvicorn main:app --reload --port 8000 &
BACKEND_PID=$!
cd ..

# 2. Start the Frontend (Streamlit - BartBot)
echo -e "\n${BLUE}[Frontend]${NC} Entering BartBot directory..."
cd BartBot || exit

# Check if BartBot has its own venv (common in Streamlit setups)
if [ -d "venv" ]; then
    source venv/bin/activate
fi

echo -e "${BLUE}[Frontend]${NC} Launching Streamlit interface..."
# We run this in the background (&)
streamlit run BartBot.py --server.port 8501 &
FRONTEND_PID=$!
cd ..

echo -e "\n${GREEN}Success! Bartholemew is awake.${NC}"
echo -e "API: http://localhost:8000 | UI: http://localhost:8501"
echo -e "Press Ctrl+C to shut down all systems.\n"

# 3. Process Cleanup
trap "echo -e '\n${RED}Shutting down Bartholemew...${NC}'; kill $BACKEND_PID $FRONTEND_PID 2>/dev/null; exit" SIGINT SIGTERM

wait