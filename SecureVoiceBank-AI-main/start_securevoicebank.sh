#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/user3/SecureVoiceBank-AI"
BACKEND_DIR="$PROJECT_ROOT/SecureVoiceBank-Backend"
FRONTEND_DIR="$PROJECT_ROOT/SecureVoiceBank-Demo"

CONDA_ENV_BIN="/home/user3/miniconda3/envs/securevoicebank-gpu/bin"
PYTHON_BIN="$CONDA_ENV_BIN/python"
NPM_BIN="$CONDA_ENV_BIN/npm"

BACKEND_HOST="127.0.0.1"
BACKEND_PORT="8000"
FRONTEND_HOST="127.0.0.1"
FRONTEND_PORT="5173"

RUN_DIR="/tmp/securevoicebank-${USER:-user3}"
BACKEND_PID_FILE="$RUN_DIR/backend.pid"
FRONTEND_PID_FILE="$RUN_DIR/frontend.pid"
BACKEND_LOG="$RUN_DIR/backend.log"
FRONTEND_LOG="$RUN_DIR/frontend.log"

mkdir -p "$RUN_DIR"
chmod 700 "$RUN_DIR"

export PATH="$CONDA_ENV_BIN:$PATH"

is_pid_running() {
    local pid="$1"
    [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null
}

is_matching_process() {
    local pid="$1"
    local pattern="$2"
    if ! is_pid_running "$pid"; then
        return 1
    fi
    if [[ -r "/proc/$pid/cmdline" ]]; then
        tr '\0' ' ' < "/proc/$pid/cmdline" | grep -q "$pattern"
        return $?
    fi
    return 1
}

port_in_use() {
    local port="$1"
    ss -tln 2>/dev/null | grep -qE "127\.0\.0\.1:${port}\b|0\.0\.0\.0:${port}\b|\[::\]:${port}\b"
}

stop_service() {
    local name="$1"
    local pid_file="$2"
    local pattern="$3"

    if [[ ! -f "$pid_file" ]]; then
        echo "[$name] No PID file found ($pid_file)."
        return 0
    fi

    local pid
    pid="$(cat "$pid_file" 2>/dev/null || true)"

    if [[ -z "$pid" ]]; then
        rm -f "$pid_file"
        return 0
    fi

    if is_matching_process "$pid" "$pattern"; then
        echo "[$name] Stopping PID $pid..."
        kill -TERM "$pid" 2>/dev/null || true
        for _ in $(seq 1 20); do
            if ! is_pid_running "$pid"; then
                break
            fi
            sleep 0.25
        done
        if is_pid_running "$pid"; then
            echo "[$name] Sending SIGKILL to PID $pid..."
            kill -KILL "$pid" 2>/dev/null || true
        fi
        echo "[$name] Stopped."
    else
        echo "[$name] PID $pid is not running or does not match expected process; cleaning stale PID file."
    fi

    rm -f "$pid_file"
}

start_backend() {
    if [[ -f "$BACKEND_PID_FILE" ]]; then
        local existing_pid
        existing_pid="$(cat "$BACKEND_PID_FILE" 2>/dev/null || true)"
        if is_matching_process "$existing_pid" "uvicorn"; then
            echo "[backend] Already running (PID $existing_pid) on http://$BACKEND_HOST:$BACKEND_PORT"
            return 0
        fi
        rm -f "$BACKEND_PID_FILE"
    fi

    if port_in_use "$BACKEND_PORT"; then
        echo "[backend] ERROR: Port $BACKEND_PORT is already in use by another process. Not modifying unrelated processes."
        return 1
    fi

    if [[ ! -x "$PYTHON_BIN" ]]; then
        echo "[backend] ERROR: Python interpreter not found at $PYTHON_BIN"
        return 1
    fi

    if [[ ! -f "$BACKEND_DIR/.env" ]]; then
        echo "[backend] NOTE: $BACKEND_DIR/.env not found. Voice detection works locally on GPU; configure .env for Deepgram + Groq CallShield."
    fi

    echo "[backend] Starting FastAPI + DF-Arena 1B (GPU) on http://$BACKEND_HOST:$BACKEND_PORT ..."
    (
        cd "$BACKEND_DIR"
        setsid "$PYTHON_BIN" -m uvicorn main:app --host "$BACKEND_HOST" --port "$BACKEND_PORT" \
            --ws-max-size 1048576 \
            </dev/null >>"$BACKEND_LOG" 2>&1 &
        echo $! > "$BACKEND_PID_FILE"
    )

    local pid
    pid="$(cat "$BACKEND_PID_FILE")"
    echo "[backend] Spawned PID $pid. Waiting for DF-Arena 1B GPU model load and /api/health..."

    for i in $(seq 1 90); do
        if ! is_pid_running "$pid"; then
            echo "[backend] ERROR: Backend exited during startup. Last 30 log lines:"
            tail -n 30 "$BACKEND_LOG" || true
            rm -f "$BACKEND_PID_FILE"
            return 1
        fi
        if curl -sf "http://$BACKEND_HOST:$BACKEND_PORT/api/health" >/dev/null 2>&1; then
            echo "[backend] Ready in ~${i}s: http://$BACKEND_HOST:$BACKEND_PORT/api/health"
            return 0
        fi
        sleep 1
    done

    echo "[backend] ERROR: Timed out waiting for /api/health after 90s. Check $BACKEND_LOG"
    return 1
}

start_frontend() {
    if [[ -f "$FRONTEND_PID_FILE" ]]; then
        local existing_pid
        existing_pid="$(cat "$FRONTEND_PID_FILE" 2>/dev/null || true)"
        if is_matching_process "$existing_pid" "vite"; then
            echo "[frontend] Already running (PID $existing_pid) on http://$FRONTEND_HOST:$FRONTEND_PORT"
            return 0
        fi
        rm -f "$FRONTEND_PID_FILE"
    fi

    if port_in_use "$FRONTEND_PORT"; then
        echo "[frontend] ERROR: Port $FRONTEND_PORT is already in use by another process. Not modifying unrelated processes."
        return 1
    fi

    if [[ ! -x "$NPM_BIN" ]]; then
        echo "[frontend] ERROR: npm not found at $NPM_BIN"
        return 1
    fi

    echo "[frontend] Starting React Vite server on http://$FRONTEND_HOST:$FRONTEND_PORT ..."
    (
        cd "$FRONTEND_DIR"
        setsid "$CONDA_ENV_BIN/node" "$FRONTEND_DIR/node_modules/vite/bin/vite.js" \
            --host "$FRONTEND_HOST" --port "$FRONTEND_PORT" --strictPort \
            </dev/null >>"$FRONTEND_LOG" 2>&1 &
        echo $! > "$FRONTEND_PID_FILE"
    )

    local pid
    pid="$(cat "$FRONTEND_PID_FILE")"
    echo "[frontend] Spawned PID $pid. Waiting for Vite..."

    for i in $(seq 1 30); do
        if ! is_pid_running "$pid"; then
            echo "[frontend] ERROR: Frontend exited during startup. Last 30 log lines:"
            tail -n 30 "$FRONTEND_LOG" || true
            rm -f "$FRONTEND_PID_FILE"
            return 1
        fi
        if curl -sf "http://$FRONTEND_HOST:$FRONTEND_PORT/" >/dev/null 2>&1; then
            echo "[frontend] Ready in ~${i}s: http://$FRONTEND_HOST:$FRONTEND_PORT/"
            return 0
        fi
        sleep 0.5
    done

    echo "[frontend] ERROR: Timed out waiting for Vite. Check $FRONTEND_LOG"
    return 1
}

show_status() {
    echo "=== SecureVoiceBank Service Status ==="
    if [[ -f "$BACKEND_PID_FILE" ]] && is_matching_process "$(cat "$BACKEND_PID_FILE")" "uvicorn"; then
        echo "Backend : RUNNING (PID $(cat "$BACKEND_PID_FILE")) -> http://$BACKEND_HOST:$BACKEND_PORT"
        curl -s "http://$BACKEND_HOST:$BACKEND_PORT/api/health" && echo ""
    else
        echo "Backend : STOPPED"
    fi

    if [[ -f "$FRONTEND_PID_FILE" ]] && is_matching_process "$(cat "$FRONTEND_PID_FILE")" "vite"; then
        echo "Frontend: RUNNING (PID $(cat "$FRONTEND_PID_FILE")) -> http://$FRONTEND_HOST:$FRONTEND_PORT"
        curl -s "http://$FRONTEND_HOST:$FRONTEND_PORT/api/health" && echo ""
    else
        echo "Frontend: STOPPED"
    fi

    echo "Logs:"
    echo "  Backend : $BACKEND_LOG"
    echo "  Frontend: $FRONTEND_LOG"
    echo "SSH Port Forwarding (run on your local machine if not auto-forwarded by VS Code):"
    echo "  ssh -L 5173:127.0.0.1:5173 -L 8000:127.0.0.1:8000 user3@10.10.180.5"
}

ACTION="${1:-start}"

case "$ACTION" in
    start)
        start_backend
        start_frontend
        echo ""
        show_status
        ;;
    stop)
        stop_service "frontend" "$FRONTEND_PID_FILE" "vite"
        stop_service "backend" "$BACKEND_PID_FILE" "uvicorn"
        ;;
    restart)
        stop_service "frontend" "$FRONTEND_PID_FILE" "vite"
        stop_service "backend" "$BACKEND_PID_FILE" "uvicorn"
        start_backend
        start_frontend
        echo ""
        show_status
        ;;
    status)
        show_status
        ;;
    *)
        echo "Usage: $0 {start|stop|restart|status}"
        exit 2
        ;;
esac
