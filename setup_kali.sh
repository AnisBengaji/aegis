#!/usr/bin/env bash
# Aegis — environment setup for Kali/Debian. Run:  bash setup_kali.sh
set -e

echo "[aegis] system packages (sensor + firewall + docker) …"
sudo apt update
sudo apt install -y suricata zeek nftables tcpreplay python3 python3-pip python3-venv git docker.io
# (zeek may be 'zeek' or 'zeekctl' depending on the repo; Suricata is the main sensor)

echo "[aegis] python environment …"
python3 -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

echo
echo "[aegis] done. Next:"
echo "  source .venv/bin/activate"
echo "  python src/make_sample_data.py"
echo "  python src/train_classifier.py --data data/sample.csv"
echo
echo "Suricata check:  suricata --build-info | head -n 3"
echo "Docker (targets): sudo systemctl enable --now docker"
