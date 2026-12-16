#!/bin/sh
# Telegram alerts from outside Python, for what the jobs cannot report themselves: a job that never started,
# a lock that timed out, a crashed interpreter (systemd OnFailure=eu-alert@%N.service), and a missing heartbeat.
#   sh deploy/alert.sh "text"              send one message
#   sh deploy/alert.sh --check-heartbeat   alert unless the last daily heartbeat reached Telegram
#                                          (after 16:00 Berlin: today's; before: yesterday's, for a catch-up run after a reboot)
# Reads TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID from the repo's .env. The bot URL goes to curl on stdin, so the token
# never shows in the process list, the journal or a log.
set -u
ROOT=$(cd "$(dirname "$0")/.." && pwd)

key() {  # value of $1 in .env (last definition wins; CR, spaces and quotes stripped)
    sed -n "s/^[[:space:]]*$1[[:space:]]*=[[:space:]]*//p" "$ROOT/.env" | tail -n 1 | tr -d '\r' \
        | sed -e 's/[[:space:]]*$//' -e 's/^"\(.*\)"$/\1/' -e "s/^'\(.*\)'\$/\1/"
}

if [ "${1:-}" = "--check-heartbeat" ]; then
    if [ "$(TZ=Europe/Berlin date +%H%M)" -ge 1600 ]; then
        want=$(TZ=Europe/Berlin date +%F)
    else
        want=$(TZ=Europe/Berlin date -d yesterday +%F)
    fi
    last=$(cat "$ROOT/data/logs/last_heartbeat.txt" 2>/dev/null | tr -d '[:space:]')
    if [ "$last" = "$want" ]; then
        echo "heartbeat for $want was sent"
        exit 0
    fi
    set -- "eu_power_desk: no heartbeat for $want (last one: ${last:-never}). Check: journalctl -u eu-daily@score, data/logs/daily.log"
fi

token=$(key TELEGRAM_BOT_TOKEN)
chat=$(key TELEGRAM_CHAT_ID)
if [ -z "$token" ] || [ -z "$chat" ]; then
    echo "Telegram is not configured in .env; message was: $1" >&2
    exit 1
fi
code=$(printf 'url = "https://api.telegram.org/bot%s/sendMessage"\ndata-urlencode = "chat_id=%s"\n' "$token" "$chat" \
    | curl -sS -o /dev/null -w '%{http_code}' --max-time 20 -K - \
        --data-urlencode "text=$1" --data-urlencode "disable_web_page_preview=true")
if [ "$code" = "200" ]; then
    echo "Telegram: sent"
else
    echo "Telegram: HTTP ${code:-none}; message was: $1" >&2
    exit 1
fi
