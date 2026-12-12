#!/usr/bin/env bash
# Install the Aegis sensor as a systemd service bound to THIS checkout.
#   sudo ./deploy/install.sh [EVE_PATH]
# EVE_PATH defaults to /var/log/suricata/eve.json.
set -euo pipefail

PROJECT="$(cd "$(dirname "$0")/.." && pwd)"
VENV="$PROJECT/.venv/bin/python"
EVE="${1:-/var/log/suricata/eve.json}"

[ -x "$VENV" ] || { echo "no venv python at $VENV — run: python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt"; exit 1; }
[ -f "$PROJECT/models/aegis_live_bundle.joblib" ] || echo "WARNING: no live model yet — run scripts/train_live.py before starting the service."


mkdir -p /etc/aegis
if [ ! -f /etc/aegis/aegis.env ]; then
  cp "$PROJECT/deploy/aegis.env.example" /etc/aegis/aegis.env
  echo "wrote /etc/aegis/aegis.env — edit it to set OLLAMA_URL."
fi

cat > /etc/systemd/system/aegis.service <<EOF
[Unit]
Description=Aegis AI-Driven NDR sensor
After=network-online.target suricata.service
Wants=network-online.target

[Service]
Type=simple
User=root
WorkingDirectory=$PROJECT
EnvironmentFile=/etc/aegis/aegis.env
ExecStart=$VENV $PROJECT/aegis_sensor.py --eve $EVE
Restart=on-failure
RestartSec=5
StandardOutput=journal
StandardError=journal
ReadWritePaths=$PROJECT
PrivateTmp=true

[Install]
WantedBy=multi-user.target
EOF

systemctl daemon-reload
systemctl enable --now aegis.service
echo
echo "aegis.service installed and started."
echo "  status:  systemctl status aegis"
echo "  logs:    journalctl -u aegis -f"
echo "  stop:    systemctl stop aegis     disable: systemctl disable aegis"
echo
echo "Hardening (optional): to run as a non-root 'aegis' user instead, create the user,"
echo "give it read access to eve.json, and add to the [Service] section:"
echo "  User=aegis"
echo "  AmbientCapabilities=CAP_NET_ADMIN CAP_NET_RAW"
echo "  NoNewPrivileges=true"
