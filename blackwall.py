import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from scapy.all import sniff, IP, TCP, UDP
import os
import collections
from multiprocessing import Process
import random
import time
import csv
import json
import ipaddress
import asyncio
import hmac
import queue
import threading
import urllib.error
import urllib.parse
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from pathlib import Path
from cryptography.fernet import Fernet, InvalidToken


BLACKLIST_FILE = Path(__file__).with_name("blackwall.blacklist.enc")
KEY_FILE = Path(__file__).with_name("blackwall.key")


def _cipher():
    if not KEY_FILE.exists():
        KEY_FILE.write_bytes(Fernet.generate_key())
        try:
            os.chmod(KEY_FILE, 0o600)
        except OSError:
            pass
    return Fernet(KEY_FILE.read_bytes())


def load_blacklist():
    if not BLACKLIST_FILE.exists():
        return set()
    try:
        values = json.loads(_cipher().decrypt(BLACKLIST_FILE.read_bytes()))
        return {(str(ip), int(port)) for ip, port in values}
    except (InvalidToken, ValueError, TypeError, json.JSONDecodeError):
        print("! Encrypted blacklist could not be read; ignoring it.")
        return set()


def save_blacklist(entries):
    payload = json.dumps(sorted(entries)).encode("utf-8")
    BLACKLIST_FILE.write_bytes(_cipher().encrypt(payload))


blacklist = load_blacklist()

# Configure BLACKWALL_API_TOKEN to enable the local read-only REST API.
API_TOKEN = os.environ.get("BLACKWALL_API_TOKEN", "")
observed_events = collections.deque(maxlen=500)
events_lock = threading.Lock()
crm_queue = queue.Queue(maxsize=500)


def record_tcp_event(event):
    with events_lock:
        observed_events.append(event)
    if os.environ.get("BLACKWALL_CRM_URL"):
        try:
            crm_queue.put_nowait(event)
        except queue.Full:
            print("! CRM event queue full; dropping event")


class BlackwallAPIHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if not API_TOKEN:
            self.send_error(503, "Set BLACKWALL_API_TOKEN to enable the API")
            return
        if not hmac.compare_digest(self.headers.get("Authorization", ""), f"Bearer {API_TOKEN}"):
            self.send_error(401, "Bearer token required")
            return
        if self.path == "/health":
            result = {"status": "ok"}
        elif self.path.startswith("/events"):
            query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
            try:
                limit = min(200, max(1, int(query.get("limit", ["100"])[0])))
            except ValueError:
                self.send_error(400, "limit must be an integer")
                return
            with events_lock:
                result = {"events": list(observed_events)[-limit:]}
        else:
            self.send_error(404, "Use /health or /events")
            return
        body = json.dumps(result).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, fmt, *args):
        print("API " + fmt % args)


def start_local_api():
    port = int(os.environ.get("BLACKWALL_API_PORT", "8765"))
    server = ThreadingHTTPServer(("127.0.0.1", port), BlackwallAPIHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"* REST API listening on http://127.0.0.1:{port} (Bearer auth required)")


def _http_post(url, data, headers):
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(request, timeout=10) as response:
        return response.read()


async def crm_delivery_worker():
    """Deliver TCP event JSON to a CRM using OAuth2 client credentials."""
    crm_url = os.environ.get("BLACKWALL_CRM_URL")
    token_url = os.environ.get("BLACKWALL_OAUTH_TOKEN_URL")
    client_id = os.environ.get("BLACKWALL_OAUTH_CLIENT_ID")
    client_secret = os.environ.get("BLACKWALL_OAUTH_CLIENT_SECRET")
    if not all((crm_url, token_url, client_id, client_secret)):
        print("! CRM delivery disabled: configure its URL and OAuth2 credentials")
        return
    token, expires_at = None, 0
    while True:
        event = await asyncio.to_thread(crm_queue.get)
        try:
            if not token or time.time() >= expires_at:
                form = urllib.parse.urlencode({
                    "grant_type": "client_credentials",
                    "client_id": client_id,
                    "client_secret": client_secret,
                }).encode("utf-8")
                raw = await asyncio.to_thread(_http_post, token_url, form, {
                    "Content-Type": "application/x-www-form-urlencoded",
                    "Accept": "application/json",
                })
                response = json.loads(raw)
                token = response["access_token"]
                expires_at = time.time() + max(30, int(response.get("expires_in", 300)) - 30)
            await asyncio.to_thread(_http_post, crm_url, json.dumps(event).encode("utf-8"), {
                "Content-Type": "application/json",
                "Authorization": f"Bearer {token}",
                "Accept": "application/json",
            })
        except (urllib.error.URLError, KeyError, ValueError, OSError) as exc:
            print(f"! CRM delivery failed: {exc}")
            token, expires_at = None, 0
        finally:
            crm_queue.task_done()


def start_crm_worker():
    if os.environ.get("BLACKWALL_CRM_URL"):
        threading.Thread(target=lambda: asyncio.run(crm_delivery_worker()), daemon=True).start()


# GPU setup
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"* Используется устройство: {device}")

# Model architecture
class FirewallBrain(nn.Module):
    def __init__(self, input_dim):
        super(FirewallBrain, self).__init__()
         
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 8),
            nn.ReLU()
        )
        
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),
            nn.Linear(16, input_dim),
            nn.Sigmoid() 
        )

    def forward(self, x):
        x = self.encoder(x)
        x = self.decoder(x)
        return x


INPUT_DIM = 6 
model = FirewallBrain(INPUT_DIM).to(device)
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# Data for training
history_buffer = collections.deque(maxlen=10000)
THRESHOLD = 0.05 


def normalize(val, max_val):
    return val / max_val if max_val > 0 else 0

#  convert packet to vector
def packet_to_features(pkt):
    if not pkt.haslayer(IP):
        return None
    
    ip_layer = pkt[IP]
    ip_src_hash = hash(ip_layer.src) % 100000 / 100000.0
    ip_dst_hash = hash(ip_layer.dst) % 100000 / 100000.0
    
    proto = 0
    sport = 0
    dport = 0
    tcp_flags = 0
    
    if pkt.haslayer(TCP):
        proto = 1.0 # TCP
        sport = normalize(pkt[TCP].sport, 65535)
        dport = normalize(pkt[TCP].dport, 65535)
        tcp_flags = normalize(int(pkt[TCP].flags), 255) # Флаги 
    elif pkt.haslayer(UDP):
        proto = 0.5 # UDP
        sport = normalize(pkt[UDP].sport, 65535)
        dport = normalize(pkt[UDP].dport, 65535)

    return [ip_src_hash, ip_dst_hash, sport, dport, proto, tcp_flags]

#  block IP and port
def block_ip(ip_address, tcp_port):
    """Record an AI-flagged TCP source in the encrypted defensive blacklist."""
    try:
        normalized_ip = str(ipaddress.ip_address(ip_address))
        port = int(tcp_port)
        if not 1 <= port <= 65535:
            return
    except (ValueError, TypeError):
        return
    entry = (normalized_ip, port)
    if entry not in blacklist:
        blacklist.add(entry)
        save_blacklist(blacklist)
        print(f"! Added suspicious TCP source {normalized_ip}, destination port {port} to encrypted blacklist")

#  Convert packet
def packet_callback(pkt):
    global THRESHOLD
    features = packet_to_features(pkt)
    if features is None:
        return

    # Convert to CUDA tensor
    features_tensor = torch.tensor([features], dtype=torch.float32).to(device)
    
    # Feature reconstruction
    model.eval()
    with torch.no_grad():
        reconstruction = model(features_tensor)
        loss = criterion(reconstruction, features_tensor).item()

    # Anomaly detection
    if loss > THRESHOLD and len(history_buffer) > 100:
        print(f"[WARN] Аномальный запрос! Loss: {loss:.4f} | {pkt[IP].src}:{pkt.sport if pkt.haslayer(TCP) else ''} -> {pkt[IP].dst}:{pkt.dport if pkt.haslayer(TCP) else ''}")
        if pkt.haslayer(TCP):
            record_tcp_event({
                "type": "anomalous_tcp",
                "source_ip": pkt[IP].src,
                "source_port": int(pkt[TCP].sport),
                "destination_ip": pkt[IP].dst,
                "destination_port": int(pkt[TCP].dport),
                "tcp_flags": str(pkt[TCP].flags),
                "anomaly_loss": float(loss),
                "timestamp": time.time(),
            })
            block_ip(pkt[IP].src, pkt[TCP].dport)
    else:
        # self-train 
        history_buffer.append(features)
        if len(history_buffer) >= 32: # Minibatch size
            model.train()
            # random batch selection 
            batch_indices = np.random.choice(len(history_buffer), 32, replace=False)
            batch = [history_buffer[i] for i in batch_indices]
            batch_tensor = torch.tensor(batch, dtype=torch.float32).to(device)
            
            # Optimization
            optimizer.zero_grad()
            outputs = model(batch_tensor)
            loss_train = criterion(outputs, batch_tensor)
            loss_train.backward()
            optimizer.step()

# sniffer and API startup
start_local_api()
start_crm_worker()
print("[*] Defensive monitor started. Listening for traffic...")
sniff(prn=packet_callback, store=0)
        

    
